
from conch_v1_5 import build_conch
import json
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import numpy as np
import torchvision
import timm
import math
from functools import partial
from timm.models.layers import trunc_normal_
from typing import Optional, Tuple, Union
import torch
import torch.nn.functional as F
from einops import einsum, rearrange
from torch import Tensor, nn
from camel.model.Moe import  SoftMoELayerWrapper, PEER, DeepseekV2MoE
import cv2 as cv
channel_mean = torch.tensor((0.485, 0.456, 0.406))
channel_std = torch.tensor((0.229, 0.224, 0.225))
MEAN = [-mean / std for mean, std in zip(channel_mean, channel_std)]
STD = [1 / std for std in channel_std]
denormalizer = torchvision.transforms.Normalize(mean=MEAN, std=STD)

def get_total_params(module: torch.nn.Module):
    total_params = 0
    for param in module.parameters():
        total_params += param.numel()
    print ('Total parameters in model: {:,}'.format(total_params))
    


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float64)
    grid_w = np.arange(grid_size, dtype=np.float64)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000 ** omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb


def MAE_reconstructe(imgs, pred, mask, log_dir, name, rank):
    imgs = imgs.detach().cpu()
    pred = pred.detach().cpu()
    mask = mask.detach().cpu()

    patch_size = int(np.sqrt(pred.shape[-1] // 3))
    pred_patches = pred.reshape(-1, pred.shape[1], patch_size, patch_size, 3)

    num_patches = int(np.sqrt(pred.shape[1]))

    reconstructed_imgs = []
    masked_imgs = []

    for img, pred_img, m in zip(imgs, pred_patches, mask):
        reconstructed_img = img.clone().permute(1, 2, 0)
        masked_img = img.clone().permute(1, 2, 0)
        H, W = img.shape[1], img.shape[2]

        for i in range(num_patches):
            for j in range(num_patches):
                idx = i * num_patches + j

                if m[idx] == 1:
                    reconstructed_img[i * patch_size:(i + 1) * patch_size, j * patch_size:(j + 1) * patch_size] = \
                        pred_img[
                            idx]
                    masked_img[i * patch_size:(i + 1) * patch_size, j * patch_size:(j + 1) * patch_size] = 0.5

        reconstructed_imgs.append(reconstructed_img.permute(2, 0, 1))
        masked_imgs.append(masked_img.permute(2, 0, 1))

        save_In = (denormalizer(imgs[0]).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        save_mask = (denormalizer(masked_imgs[0]).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        save_pred = (denormalizer(reconstructed_imgs[0]).permute(1, 2, 0).numpy() * 255).astype(np.uint8)

        combined_image = np.concatenate((save_In, save_mask, save_pred), axis=1)

        cv.imwrite(f'{log_dir}/logging/roc_image_{name}/{rank}.png', combined_image)


##################################  Attention  ##################################################


def scaled_dot_product_gqa(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        dropout: float = 0.0,
        scale: Optional[float] = None,
        mask: Optional[Tensor] = None,
        is_causal: Optional[bool] = None,
        need_weights: bool = False,
        average_attn_weights: bool = False,
        force_grouped: bool = False,
):
    """Scaled dot product attention with support for grouped queries.

    Einstein notation:
    - b: batch size
    - n / s: sequence length
    - h: number of heads
    - g: number of groups
    - d: dimension of query/key/value

    Args:
        query: Query tensor of shape (b, n, h, d)
        key: Key tensor of shape (b, s, h, d)
        value: Value tensor of shape (b, s, h, d)
        dropout: Dropout probability (default: 0.0)
        scale: Scale factor for query (default: d_query ** 0.5)
        mask: Mask tensor of shape (b, n, s) or (b, s). If 'ndim == 2', the mask is
            applied to all 'n' rows of the attention matrix. (default: None)
        force_grouped: If True, apply grouped-query attention even if the number of
            heads is equal for query, key, and value. (default: False)

    Returns:
        2-tuple of:
        - Attention output with shape (b, n, h, d)
        - (Optional) Attention weights with shape (b, h, n, s). Only returned if
          'need_weights' is True.
    """
    if (mask is not None) and (is_causal is not None):
        raise ValueError(
            "Only one of 'mask' and 'is_causal' should be provided, but got both."
        )
    elif not query.ndim == key.ndim == value.ndim == 4:
        raise ValueError(
            f"Expected query, key, and value to be 4-dimensional, but got shapes "
            f"{query.shape}, {key.shape}, and {value.shape}."
        )

    # Move sequence length dimension to axis 2.
    # This makes the attention operations below *much* faster.
    query = rearrange(query, "b n h d -> b h n d")
    key = rearrange(key, "b s h d -> b h s d")
    value = rearrange(value, "b s h d -> b h s d")

    bq, hq, nq, dq = query.shape
    bk, hk, nk, dk = key.shape
    bv, hv, nv, dv = value.shape
    if not (bq == bk == bv and dq == dk == dv):
        raise ValueError(
            "Expected query, key, and value to have the same batch size (dim=0) and "
            f"embedding dimension (dim=3), but got query: {query.shape}, "
            f"key: {key.shape}, and value: {value.shape}."
        )
    elif (hk != hv) or (nk != nv):
        raise ValueError(
            "Expected key and value to have the same size in dimensions 1 and 2, but "
            f"got key: {key.shape} and value: {value.shape}."
        )
    elif hq % hk != 0:
        raise ValueError(
            "Expected query heads to be a multiple of key/value heads, but got "
            f"query: {query.shape} and key/value: {key.shape}."
        )

    if scale is None:
        scale = query.size(-1) ** 0.5
    query = query / scale

    num_head_groups = hq // hk
    query = rearrange(query, "b (h g) n d -> b g h n d", g=num_head_groups)
    similarity = einsum(query, key, "b g h n d, b h s d -> b g h n s")

    if is_causal:
        # Mask out the upper triangular portion of the attention matrix. This prevents
        # the model from attending to tokens in the future.
        mask = torch.ones((bq, nq, nk), device=query.device, dtype=torch.bool).tril_()

    if mask is not None:
        # Expand mask to match the shape of the attention matrix.
        # If mask is 2D, assume that it is applied to the key/value sequence dimension.
        # Else if mask is 3D, assume that it is applied to the query/key/value sequence
        # dimension for all attention heads.
        #
        # Users could also provide a 4D mask, which is applied to the query/key/value
        # sequence dimension for each attention head (though I don't have a particular
        # use case in mind for that).
        if mask.ndim == 2:
            mask = rearrange(mask, "b s -> b () () () s")
        elif mask.ndim == 3:
            mask = rearrange(mask, "b n s -> b () () n s")
        # Mask similarity values by setting them to negative infinity.  This guarantees
        # that they will not contribute to the softmax computation below.
        similarity.masked_fill_(~mask, torch.finfo(similarity.dtype).min)

    attention = F.softmax(similarity, dim=-1)
    if dropout > 0.0:
        attention = F.dropout(attention, p=dropout)

    # Apply attention matrix to the value Tensor.
    out = einsum(attention, value, "b g h n s, b h s d -> b g h n d")
    # Move head dimension back to axis 2
    out = rearrange(out, "b g h n d -> b n (h g) d")

    attn_weights: Optional[Tensor] = None
    if need_weights:
        # Move the sequence dimensions back to positions 1, 2.  Move the head dimension
        # to position 3.  This more closely matches the return shape of the attention
        # output: (b, n, h, d).
        attn_weights = rearrange(attention, "b g h n s -> b n s (h g)")
        if average_attn_weights:
            attn_weights = attn_weights.mean(dim=1)

    return out, attn_weights


class MultiheadGQA(nn.Module):
    """Multi-head grouped query attention (GQA) layer.

    Reference:
        "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"
        https://arxiv.org/pdf/2305.13245v1.pdf

    GQA is a variant of multihead attention (MHA) that uses fewer write heads
    (key / value) than query heads.  GQA can be viewed as a generalization of
    multi-query attention (MQA), which uses a single write head. GQA and MQA give
    significant speedups over standard MHA in decoder layers, with minimal loss in
    accuracy. In the paper, GQA is shown to be more accurate than MQA, while still
    having a significant speedup over MHA.

    NOTE: The original authors only benchmark GQA by adapting the T5 (XL or XXL) model
    from MHA to GQA.  As a result, they do not mention parameter initialization or
    layer normalization strategies.  I follow the best practices laid out in the
    MAGNETO paper, which improves Transformer performance through better parameter
    initialization and layer norm placement.  See:
        https://arxiv.org/pdf/2210.06423.pdf, Fig. 2
    """

    def __init__(
            self,
            embed_dim: int,
            query_heads: int,
            kv_heads: int,
            dropout: float = 0.0,
            bias: bool = True,
            gamma_init: float = 1.0,
    ):
        super().__init__()
        self.query_heads = query_heads
        self.kv_heads = kv_heads
        self.dropout = dropout
        self.gamma_init = gamma_init

        if self.query_heads % self.kv_heads != 0:
            raise ValueError(
                f"query_heads ({query_heads}) must be divisible by "
                f"kv_heads ({kv_heads})"
            )
        elif (embed_dim % self.query_heads != 0) or (embed_dim % self.kv_heads != 0):
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by "
                f"query_heads ({query_heads}) and kv_heads ({kv_heads})"
            )

        head_dim = embed_dim // query_heads
        if not head_dim % 8 == 0:
            raise ValueError(
                f"head_dim (embed_dim / num_heads = {head_dim}) must be divisible by 8"
            )
        if not head_dim <= 128:
            raise ValueError(
                f"head_dim (embed_dim / num_heads = {head_dim}) must be <= 128"
            )

        # Query projection layer is the same as in vanilla MHA.
        self.q_proj = nn.Linear(
            embed_dim, embed_dim, bias=bias
        )
        # Key/value projection layers have a smaller output dimension, so that
        # the we have fewer key/value attention heads after reshaping.
        kv_embed_dim = embed_dim // query_heads * kv_heads
        self.k_proj = nn.Linear(
            embed_dim, kv_embed_dim, bias=bias
        )
        self.v_proj = nn.Linear(
            embed_dim, kv_embed_dim, bias=bias
        )

        # Grouped attention output will have the same embedding dimension as the
        # key/value Tensors.  So the output projection layer needs to accept the
        # same dimension (kv_embed_dim).

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_normal_(self.q_proj.weight)
        if self.q_proj.bias is not None:
            nn.init.constant_(self.q_proj.bias, 0)
        nn.init.xavier_normal_(self.k_proj.weight)
        if self.k_proj.bias is not None:
            nn.init.constant_(self.k_proj.bias, 0)
        nn.init.xavier_normal_(self.v_proj.weight, gain=self.gamma_init)
        if self.v_proj.bias is not None:
            nn.init.constant_(self.v_proj.bias, 0)

    def forward(
            self,
            query: Tensor,
            key: Tensor,
            value: Tensor,
            need_weights: bool = False,
            is_causal: bool = False,
            average_attn_weights: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        # Notation:
        #   b - batch size
        #   n - sequence length
        #   h - number of heads
        #   d - embedding dimension
        #
        # Input shape: (b, n, d)
        q: Tensor = self.q_proj(query)
        k: Tensor = self.k_proj(key)
        v: Tensor = self.v_proj(value)

        # Unfold 'd' dimension into 'h' separate attention heads.
        q = rearrange(q, "b n (h d) -> b n h d", h=self.query_heads)
        k = rearrange(k, "b n (h d) -> b n h d", h=self.kv_heads)
        v = rearrange(v, "b n (h d) -> b n h d", h=self.kv_heads)
        # Apply attention, then fold 'h' attention heads back into 'd'.
        x, attn = scaled_dot_product_gqa(
            query=q,
            key=k,
            value=v,
            is_causal=is_causal,
            need_weights=need_weights,
            average_attn_weights=average_attn_weights,
            force_grouped=False,
        )
        x = rearrange(x, "b n h d -> b n (h d)")

        return x


class LoRALayer(nn.Module):
    def __init__(self, in_features, out_features, rank=4, alpha=1.0):
        super().__init__()
        self.rank = rank
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        self.scaling = alpha / rank
        self.reset_parameters()

    def reset_parameters(self):
        # He initialization
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.lora_B(self.lora_A(x)) * self.scaling


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., Group=None,
                 lora_rank=4, use_lora=False):
        super().__init__()
        self.group = Group
        self.use_lora = use_lora
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.qkv_lora = LoRALayer(dim, dim * 3, rank=lora_rank)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_lora = LoRALayer(dim, dim, rank=lora_rank)

        self.proj_drop = nn.Dropout(proj_drop)

        if Group is not None:
            self.MQGA = MultiheadGQA(embed_dim=dim, query_heads=num_heads, kv_heads=num_heads // Group)

    def forward(self, x):
        B, N, C = x.shape

        if self.group is None:
            if self.use_lora is True:
                qkv = (self.qkv(x) + self.qkv_lora(x)).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2,
                                                                                                                     0,
                                                                                                                     3,
                                                                                                                     1,
                                                                                                                     4)
            else:
                qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            x = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
        else:
            x = self.MQGA(x, x, x)
        if self.use_lora is True:
            x = self.proj(x) + self.proj_lora(x)
        else:
            x = self.proj(x)
        x = self.proj_drop(x)
        return x



def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """

    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, MoE=False, MoEs='DeepseekMoE',
                 num_expert=12, share_expert=1, topk=2, slots=2, peer_head=8, peer_num_experts_per_head=8,
                 peer_dim_key=128,
                 group=None, lora_rank=4, use_lora=False):
        super().__init__()
        self.moe = MoE

        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop,
            Group=group,
            lora_rank=lora_rank, use_lora=use_lora)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        mlp_hidden_dim = int(dim * mlp_ratio)

        if MoE:
            if MoEs == 'DeepseekMoE':
                self.moe_layer = DeepseekV2MoE(num_expert=num_expert, top_k=topk, num_share_expert=share_expert,
                                               input_dim=dim, output_dim=dim, batch_gate=False,
                                               experts_layer=Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                                                                 act_layer=act_layer, drop=drop),
                                               share_experts_layer=Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                                                                       act_layer=act_layer, drop=drop))

            elif MoEs == 'SoftMoE':
                self.moe_layer = SoftMoELayerWrapper(dim=dim,
                                                     num_experts=num_expert,
                                                     slots_per_expert=slots,
                                                     expert=Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                                                                act_layer=act_layer, drop=drop),
                                                     normalize=True)
            elif MoEs == 'PEER':
                self.moe_layer = PEER(
                    dim=dim,
                    heads=peer_head,  # tested up to 32 - (hk = heads * num_experts_per_head (16))
                    num_experts=num_expert,  # he chose 1 million
                    num_experts_per_head=peer_num_experts_per_head,  # he settled on 16, but was 32 in PKM paper
                    dim_key=peer_dim_key,
                    pre_rmsnorm=True)


        else:
            self.norm2 = norm_layer(dim)
            self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):

        y = self.attn(self.norm1(x))

        x = x + self.drop_path(y)

        if self.moe:

            x = x + self.drop_path(self.moe_layer(x))
        else:

            x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()

        num_patches = (img_size // patch_size) * (img_size // patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class VisionTransformer(nn.Module):
    """ Vision Transformer """

    def __init__(self, img_size=256, patch_size=16, in_chans=3, num_classes=0, pos_embed_mode='learn', embed_dim=768,
                 depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm, moe_layers=[16, 17, 18, 19, 20, 21, 22, 23],
                 MoEs='DeepseekMoE', num_expert=6, share_expert=1, topk=2, slots=2, peer_head=8,
                 peer_num_experts_per_head=8, peer_dim_key=128,
                 group=None, lora_rank=4, use_lora=False, **kwargs):
        super().__init__()
        self.num_features = self.embed_dim = embed_dim
        self.pos_embed_mode = pos_embed_mode
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.masked_embed =  nn.Parameter(torch.randn(1, 1, embed_dim))
        trunc_normal_(self.masked_embed, std=.02)
        trunc_normal_(self.pos_embed, std=.02)
        trunc_normal_(self.cls_token, std=.02)
        if self.pos_embed_mode == 'cos':
            pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.patch_embed.num_patches ** .5),
                                                cls_token=True)
            self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, group=group,
                lora_rank=lora_rank, use_lora=use_lora, num_expert=num_expert, share_expert=share_expert, topk=topk,
                slots=slots,
                peer_head=peer_head, peer_num_experts_per_head=peer_num_experts_per_head, peer_dim_key=peer_dim_key,
                MoE=True if i in moe_layers else False)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)

        # Classifier head
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def interpolate_pos_encoding(self, x, w, h):
        npatch = x.shape[1] - 1
        N = self.pos_embed.shape[1] - 1
        if npatch == N and w == h:
            return self.pos_embed
        class_pos_embed = self.pos_embed[:, 0]
        patch_pos_embed = self.pos_embed[:, 1:]
        dim = x.shape[-1]
        w0 = w // self.patch_embed.patch_size
        h0 = h // self.patch_embed.patch_size
        # we add a small number to avoid floating point error in the interpolation
        # see discussion at https://github.com/facebookresearch/dino/issues/8
        w0, h0 = w0 + 0.1, h0 + 0.1
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(1, int(math.sqrt(N)), int(math.sqrt(N)), dim).permute(0, 3, 1, 2),
            scale_factor=(w0 / math.sqrt(N), h0 / math.sqrt(N)),
            mode='bicubic',
        )
        assert int(w0) == patch_pos_embed.shape[-2] and int(h0) == patch_pos_embed.shape[-1]
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)

    def random_masking(self, x, mask_ratio,apply_mask_value=False):
        """
        Perform per-sample random masking by per-sample shuffling.
        Per-sample shuffling is done by argsort random noise.
        x: [N, L, D], sequence
        """
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - mask_ratio))

        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]

        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)

        # Apply the mask value if required
        if apply_mask_value:

            x_masked = x.clone()
            x_masked[mask.bool()] = self.masked_embed

        return x_masked, mask, ids_restore

       

    def prepare_tokens(self, x):
        B, nc, w, h = x.shape
        x = self.patch_embed(x)  # patch linear embedding

        if self.pos_embed_mode == 'learn':
            # add the [CLS] token to the embed patch tokens
            cls_tokens = self.cls_token.expand(B, -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)
            # add positional encoding to each token
            x = x + self.interpolate_pos_encoding(x, w, h)

        elif self.pos_embed_mode == 'cos':
            current_length = self.pos_embed[:, 1:, :].size(1)
            target_length = x.size(1)
            if current_length != target_length:
                patch_pos_embed = self.pos_embed[:, 1:, :]
                patch_pos_embed = F.interpolate(
                    patch_pos_embed.permute(0, 2, 1),
                    size=target_length,
                    mode='linear',
                    align_corners=True
                ).permute(0, 2, 1)
                x = x + patch_pos_embed
            else:
                x = x + self.pos_embed[:, 1:, :]
        else:
            print('Position encoding mode error')
        return self.pos_drop(x)

    def prepare_tokens_mask(self, x, mask_ratio,apply_mask_value):
        B, nc, w, h = x.shape
        x = self.patch_embed(x)  # patch linear embedding

        x = x + self.pos_embed[:, 1:, :]

        x, mask, ids_restore = self.random_masking(x, mask_ratio,apply_mask_value)

        # add the [CLS] token to the embed patch tokens
        cls_token = self.cls_token + self.pos_embed[:, :1, :]

        cls_tokens = cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        return self.pos_drop(x), mask, ids_restore

    def forward(self, x, mask_ratio=None,apply_mask_value=False):
        feature = []

        if mask_ratio is not None:
            x, mask, ids_restore = self.prepare_tokens_mask(x, mask_ratio,apply_mask_value)

        else:
            x = self.prepare_tokens(x)

        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if (i + 1) % (len(self.blocks) // 4) == 0:
                feature.append(x)
        
        if mask_ratio is not None:
            return x, mask, ids_restore
        else:
            x = self.norm(x)
            x = x[:, 0]
            feature.append(x)
            return feature


def vit_tiny(patch_size=16, moe_layers=[], pos_embed_mode='learn',
             MoEs='DeepseekMoE', num_expert=2, share_expert=1, topk=1, slots=2, peer_head=8,
             peer_num_experts_per_head=8, peer_dim_key=128, lora_rank=4, use_lora=False, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size, embed_dim=192, depth=12, num_heads=3, mlp_ratio=4, pos_embed_mode=pos_embed_mode,
        MoEs=MoEs, num_expert=num_expert, share_expert=share_expert, topk=topk, slots=slots, peer_head=peer_head,
        peer_num_experts_per_head=peer_num_experts_per_head, peer_dim_key=peer_dim_key,
        qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), moe_layers=moe_layers, lora_rank=lora_rank,
        use_lora=use_lora, **kwargs)
    return model


def vit_small(patch_size=16, moe_layers=[], pos_embed_mode='learn',
              MoEs='DeepseekMoE', num_expert=2, share_expert=1, topk=1, slots=2, peer_head=8,
              peer_num_experts_per_head=8, peer_dim_key=128, lora_rank=4, use_lora=False, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size, embed_dim=384, depth=12, num_heads=6, mlp_ratio=4, pos_embed_mode=pos_embed_mode,
        MoEs=MoEs, num_expert=num_expert, share_expert=share_expert, topk=topk, slots=slots, peer_head=peer_head,
        peer_num_experts_per_head=peer_num_experts_per_head, peer_dim_key=peer_dim_key,
        qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), moe_layers=moe_layers, lora_rank=lora_rank,
        use_lora=use_lora, **kwargs)
    return model


def vit_base(patch_size=16, moe_layers=[], pos_embed_mode='learn',
             MoEs='DeepseekMoE', num_expert=2, share_expert=1, topk=1, slots=2, peer_head=8,
             peer_num_experts_per_head=8, peer_dim_key=128, lora_rank=4, use_lora=False, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, pos_embed_mode=pos_embed_mode,
        MoEs=MoEs, num_expert=num_expert, share_expert=share_expert, topk=topk, slots=slots, peer_head=peer_head,
        peer_num_experts_per_head=peer_num_experts_per_head, peer_dim_key=peer_dim_key,
        qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), moe_layers=moe_layers, group=None,
        lora_rank=lora_rank, use_lora=use_lora, **kwargs)
    return model


def vit_large(patch_size=16, moe_layers=[], pos_embed_mode='learn',
              MoEs='DeepseekMoE', num_expert=2, share_expert=1, topk=1, slots=2, peer_head=8,
              peer_num_experts_per_head=8, peer_dim_key=128, lora_rank=4, use_lora=False, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4, pos_embed_mode=pos_embed_mode,
        MoEs=MoEs, num_expert=num_expert, share_expert=share_expert, topk=topk, slots=slots, peer_head=peer_head,
        peer_num_experts_per_head=peer_num_experts_per_head, peer_dim_key=peer_dim_key,
        qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), moe_layers=moe_layers, lora_rank=lora_rank,
        use_lora=use_lora, **kwargs)
    return model

def vit_huge(patch_size=16, moe_layers=[], pos_embed_mode='learn',
              MoEs='DeepseekMoE', num_expert=2, share_expert=1, topk=1, slots=2, peer_head=8,
              peer_num_experts_per_head=8, peer_dim_key=128, lora_rank=4, use_lora=False, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size, embed_dim=1280, depth=32, num_heads=16, mlp_ratio=4, pos_embed_mode=pos_embed_mode,
        MoEs=MoEs, num_expert=num_expert, share_expert=share_expert, topk=topk, slots=slots, peer_head=peer_head,
        peer_num_experts_per_head=peer_num_experts_per_head, peer_dim_key=peer_dim_key,
        qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), moe_layers=moe_layers, lora_rank=lora_rank,
        use_lora=use_lora, **kwargs)
    return model
#############

class MAE_VisionTransformer(nn.Module):
    """ Vision Transformer """

    def __init__(self, patch_size=16, embed_dim=768, decoder_embed_dim=384, num_heads=6, decoder_depth=6,
                 norm_layer=nn.LayerNorm, norm_pix_loss=False,
                 ViT_backbone=None, mask_ratio=0.7, **kwargs):
        super().__init__()
        self.norm_pix_loss = norm_pix_loss
        self.ViT_backbone = ViT_backbone
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        # MAE decoder specifics
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        num_patches = self.ViT_backbone.patch_embed.num_patches

        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim),
                                              requires_grad=False)  # fixed sin-cos embedding
        decoder_pos_embed = get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1],
                                                    int(num_patches ** .5), cls_token=True)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        self.decoder_blocks = nn.ModuleList([
            Block(
                dim=decoder_embed_dim, num_heads=num_heads, mlp_ratio=4, qkv_bias=True, qk_scale=None,
                drop=0.1, attn_drop=0.1, drop_path=0.0, norm_layer=norm_layer, MoE=False)

            for i in range(decoder_depth)])
        self.norm = norm_layer(embed_dim)

        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size ** 2 * 3, bias=True)  # decoder to patch

    def get_pixel_label_2d(
            self, input_img: torch.Tensor, mask: torch.Tensor, norm: bool = True
    ) -> torch.Tensor:
        # mask (boolean tensor): True must correspond to *masked*
        input_img = input_img.permute(0, 2, 3, 1)

        size = self.pred_stride
        label = input_img.unfold(1, size, size).unfold(2, size, size)
        label = label.flatten(1, 2).flatten(2)
        label = label[mask]
        if norm:
            mean = label.mean(dim=-1, keepdim=True)
            var = label.var(dim=-1, keepdim=True)
            label = (label - mean) / (var + 1.0e-6) ** 0.5

    def patchify(self, imgs):
        """
        imgs: (N, 3, H, W)
        x: (N, L, patch_size**2 *3)
        """
        p = self.patch_size
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], 3, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p ** 2 * 3))
        return x

    def forward_decoder(self, x, ids_restore):
        # embed tokens
        x = self.decoder_embed(x)

        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)

        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)  # no cls token

        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))  # unshuffle

        x = torch.cat([x[:, :1, :], x_], dim=1)  # append cls token

        x = x + self.decoder_pos_embed

        # apply Transformer blocks
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)

        # predictor projection
        x = self.decoder_pred(x)

        # remove cls token
        x = x[:, 1:, :]

        return x

    def forward_loss(self, imgs, pred, mask):
        """
        imgs: [N, 3, H, W]
        pred: [N, L, p*p*3]
        mask: [N, L], 0 is keep, 1 is remove, 
        """
        target = self.patchify(imgs)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.e-6) ** .5

        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)  # [N, L], mean loss per patch

        loss = (loss * mask).sum() / mask.sum()  # mean loss on removed patches
        return loss

    def forward(self, imgs):
        latent, mask, ids_restore = self.ViT_backbone(imgs, self.mask_ratio)
        pred = self.forward_decoder(latent, ids_restore)  # [N, L, p*p*3]
        loss = self.forward_loss(imgs, pred, mask)

        # label = self.get_pixel_label_2d(imgs, mask)

        return loss, pred, mask


##############3   MAE

def Mae_vit_small(patch_size=16, decoder_embed_dim=384, num_heads=6, decoder_depth=2,
                  moe_layers=[], MoEs='DeepseekMoE',
                  num_expert=2, share_expert=1, topk=1, slots=2, peer_head=8, peer_num_experts_per_head=8,
                  peer_dim_key=128,
                  mask_ratio=0.7, **kwargs):
    model = MAE_VisionTransformer(patch_size=patch_size, embed_dim=384, decoder_embed_dim=decoder_embed_dim, pos_embed_mode='cos',
                                  num_heads=num_heads, decoder_depth=decoder_depth, norm_layer=nn.LayerNorm,
                                  norm_pix_loss=False,
                                  ViT_backbone=vit_small(patch_size=patch_size, moe_layers=moe_layers,
                                                         MoEs=MoEs, num_expert=num_expert, share_expert=share_expert,
                                                         topk=topk, slots=slots,
                                                         peer_head=peer_head,
                                                         peer_num_experts_per_head=peer_num_experts_per_head,
                                                         peer_dim_key=peer_dim_key),
                                  mask_ratio=mask_ratio)
    return model


def Mae_vit_base(patch_size=16, decoder_embed_dim=768, num_heads=12, decoder_depth=2,
                 moe_layers=[], MoEs='DeepseekMoE',
                 num_expert=2, share_expert=1, topk=1, slots=2, peer_head=8, peer_num_experts_per_head=8,
                 peer_dim_key=128,
                 mask_ratio=0.7, **kwargs):
    model = MAE_VisionTransformer(patch_size=patch_size, embed_dim=768, decoder_embed_dim=decoder_embed_dim, pos_embed_mode='cos',
                                  num_heads=num_heads, decoder_depth=decoder_depth, norm_layer=nn.LayerNorm,
                                  norm_pix_loss=False,
                                  ViT_backbone=vit_base(patch_size=patch_size, moe_layers=moe_layers,
                                                        MoEs=MoEs, num_expert=num_expert, share_expert=share_expert,
                                                        topk=topk, slots=slots,
                                                        peer_head=peer_head,
                                                        peer_num_experts_per_head=peer_num_experts_per_head,
                                                        peer_dim_key=peer_dim_key),
                                  mask_ratio=mask_ratio)
    return model


def Mae_vit_large(patch_size=16, decoder_embed_dim=1024, num_heads=16, decoder_depth=2, moe_layers=[],
                  MoEs='DeepseekMoE',
                  num_expert=2, share_expert=1, topk=1, slots=2, peer_head=8, peer_num_experts_per_head=8,
                  peer_dim_key=128,
                  mask_ratio=0.7, **kwargs):
    model = MAE_VisionTransformer(patch_size=patch_size, embed_dim=1024, decoder_embed_dim=decoder_embed_dim, pos_embed_mode='cos',
                                  num_heads=num_heads, decoder_depth=decoder_depth, norm_layer=nn.LayerNorm,
                                  norm_pix_loss=False,
                                  ViT_backbone=vit_large(patch_size=patch_size, moe_layers=moe_layers,
                                                         MoEs=MoEs, num_expert=num_expert, share_expert=share_expert,
                                                         topk=topk, slots=slots,
                                                         peer_head=peer_head,
                                                         peer_num_experts_per_head=peer_num_experts_per_head,
                                                         peer_dim_key=peer_dim_key),
                                  mask_ratio=mask_ratio)
    return model


###############


class VIT_S(nn.Module):
    def __init__(self, Linear_only=False, num_class=2, moe_layers=[], MoEs='DeepseekMoE', pos_embed_mode='learn',
                 num_expert=2, share_expert=1, topk=1, slots=2, peer_head=8, peer_num_experts_per_head=8,
                 peer_dim_key=128, lora_rank=4, use_lora=False, **kwargs):
        super().__init__()
        self.vit = vit_small(moe_layers=moe_layers, pos_embed_mode=pos_embed_mode,
                             MoEs=MoEs, num_expert=num_expert, share_expert=share_expert, topk=topk, slots=slots,
                             peer_head=peer_head, peer_num_experts_per_head=peer_num_experts_per_head,
                             peer_dim_key=peer_dim_key,
                             lora_rank=lora_rank, use_lora=use_lora)

        self.Linear = nn.Linear(384, num_class)
        self.f = Linear_only

    def forward(self, x):
        feature = self.vit(x)
        out = feature[-1]
        out = self.Linear(out)
        if self.f:
            return out
        else:
            return out, feature



class VIT_S_MoE(nn.Module):
    def __init__(self, Linear_only=False, num_class=2, moe_layers=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], MoEs='DeepseekMoE', pos_embed_mode='learn',
                 num_expert=8, share_expert=0, topk=1, slots=2, peer_head=8, peer_num_experts_per_head=8,
                 peer_dim_key=128, lora_rank=4, use_lora=False, **kwargs):
        super().__init__()
        self.vit = vit_small(moe_layers=moe_layers, pos_embed_mode=pos_embed_mode,
                             MoEs=MoEs, num_expert=num_expert, share_expert=share_expert, topk=topk, slots=slots,
                             peer_head=peer_head, peer_num_experts_per_head=peer_num_experts_per_head,
                             peer_dim_key=peer_dim_key,
                             lora_rank=lora_rank, use_lora=use_lora)

        self.Linear = nn.Linear(384, num_class)
        self.f = Linear_only

    def forward(self, x):
        feature = self.vit(x)
        out = feature[-1]
        out = self.Linear(out)
        if self.f:
            return out
        else:
            return out, feature


class VIT_B(nn.Module):
    def __init__(self, Linear_only=False, num_class=2, moe_layers=[], MoEs='DeepseekMoE', pos_embed_mode='learn',
                 num_expert=2, share_expert=1, topk=1, slots=2, peer_head=8, peer_num_experts_per_head=8,
                 peer_dim_key=128, lora_rank=4, use_lora=False, **kwargs):
        super().__init__()
        self.vit = vit_base(moe_layers=moe_layers, pos_embed_mode=pos_embed_mode,
                            MoEs=MoEs, num_expert=num_expert, share_expert=share_expert, topk=topk, slots=slots,
                            peer_head=peer_head, peer_num_experts_per_head=peer_num_experts_per_head,
                            peer_dim_key=peer_dim_key,
                            lora_rank=lora_rank, use_lora=use_lora)

        self.Linear = nn.Linear(768, num_class)
        self.f = Linear_only

    def forward(self, x):
        feature = self.vit(x)
        out = feature[-1]
        out = self.Linear(out)
        if self.f:
            return out
        else:
            return out, feature


class VIT_L(nn.Module):
    def __init__(self, Linear_only=False, num_class=2, moe_layers=[], MoEs='DeepseekMoE', pos_embed_mode='learn',
                 num_expert=2, share_expert=1, topk=1, slots=2, peer_head=8, peer_num_experts_per_head=8,
                 peer_dim_key=128, lora_rank=4, use_lora=False, **kwargs):
        super().__init__()
        self.vit = vit_large(moe_layers=moe_layers, pos_embed_mode=pos_embed_mode,
                             MoEs=MoEs, num_expert=num_expert, share_expert=share_expert, topk=topk, slots=slots,
                             peer_head=peer_head, peer_num_experts_per_head=peer_num_experts_per_head,
                             peer_dim_key=peer_dim_key,
                             lora_rank=lora_rank, use_lora=use_lora)

        self.Linear = nn.Linear(1024, num_class)

        self.f = Linear_only

    def forward(self, x):
        feature = self.vit(x)
        out = feature[-1]
        out = self.Linear(out)

        if self.f:
            return out
        else:
            return out, feature


class VIT_H(nn.Module):
    def __init__(self, Linear_only=False, num_class=2, moe_layers=[], MoEs='DeepseekMoE', pos_embed_mode='learn',
                 num_expert=2, share_expert=1, topk=1, slots=2, peer_head=8, peer_num_experts_per_head=8,
                 peer_dim_key=128, lora_rank=4, use_lora=False, **kwargs):
        super().__init__()
        self.vit = vit_huge(moe_layers=moe_layers, pos_embed_mode=pos_embed_mode,
                             MoEs=MoEs, num_expert=num_expert, share_expert=share_expert, topk=topk, slots=slots,
                             peer_head=peer_head, peer_num_experts_per_head=peer_num_experts_per_head,
                             peer_dim_key=peer_dim_key,
                             lora_rank=lora_rank, use_lora=use_lora)

        self.Linear = nn.Linear(1280, num_class)

        self.f = Linear_only

    def forward(self, x):
        feature = self.vit(x)
        out = feature[-1]
        out = self.Linear(out)

        if self.f:
            return out
        else:
            return out, feature




