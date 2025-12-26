import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import os
os.environ['TORCH_DISTRIBUTED_DEBUG'] = 'DETAIL'
class DiceLossV1(nn.Module):
    """
    different from normal dice loss
    for image with no positive mask, only calculate dice for background
    for positive image, only calculate positive pixel
    """
    def __init__(self, smooth=1e-7, weight=None):
        """
        Diceloss for segmentation
        :param smooth: smooth value for fraction
        :param weight: class weight
        """
        super(DiceLossV1, self).__init__()
        self.smooth = smooth
        if weight is not None:
            weight = torch.tensor(weight).float()
        self.weight = weight

    def forward(self, gt, logits, reduction='mean'):
        """
        code from https://github.com/kevinzakka/pytorch-goodies/blob/master/losses.py
        Note that PyTorch optimizers minimize a loss. In this case,
        we would like to maximize the dice loss so we return the negated dice loss.
        :param gt: a tensor of shape [B, 1 , H, W]
        :param logits: a tensor of shape [B, C, H, W]. Corresponds to the raw output or logit of the model.
        :param reduction:
        :return:
            dice_loss: dice loss
        """
        num_classes = logits.shape[1]
        gt = (gt.long())
        if num_classes == 1:
            gt_1_hot = torch.eye(num_classes + 1).cuda()[gt.squeeze(1)]  # B,H,W,2
            gt_1_hot = gt_1_hot.permute(0, 3, 1, 2).float()  # B,2,H,W
            gt_1_hot = torch.cat([gt_1_hot[:, 0:1, :, :],
                                  gt_1_hot[:, 1:2, :, :]],
                                 dim=1)
            pos_prob = torch.sigmoid(logits)  # B,1,H,W
            neg_prob = 1 - pos_prob  # B,1,H,W
            probas = torch.cat([neg_prob, pos_prob], dim=1)  # B,2,H,W
        else:
            gt_1_hot = torch.eye(num_classes)[gt.squeeze(1)]  # B,H,W,cls
            gt_1_hot = gt_1_hot.permute(0, 3, 1, 2).float()  # B,cls,H,W
            probas = F.softmax(logits, dim=1)  # B,cls,H,W

        gt_1_hot = gt_1_hot.type(logits.type())

        # whether gt have pos pixel
        is_pos = gt.gt(0).sum(dim=(1, 2, 3)).gt(0)  # B

        dims = tuple(range(2, logits.ndimension()))
        intersection = torch.sum(probas * gt_1_hot, dims)  # B,cls
        cardinality = torch.sum(probas + gt_1_hot, dims)  # B,cls
        dice_coff = 2 * intersection / (cardinality + self.smooth)  # B,cls
        if reduction == 'none':
            dice_coff = torch.where(is_pos, dice_coff[:, 1:].mean(1), dice_coff[:, 0])
            return dice_coff
        dice_loss = 1 - dice_coff
        if self.weight is not None:
            weight = self.weight.cuda()  # cls
            dice_loss = weight * dice_loss  # B, cls

        dice_loss = (torch.where(is_pos, dice_loss[:, 1:].mean(1), dice_loss[:, 0])).mean()

        return dice_loss

class BceLoss(nn.Module):
    def __init__(self, weight=None):
        """
        Computes the weighted binary cross-entropy loss.
        :param weight: a scalar representing the weight attributed
                        to the positive class. This is especially useful for
                        an imbalanced dataset.
        """
        super(BceLoss, self).__init__()
        if weight is not None:
            if isinstance(weight, (list, tuple)) and len(weight) == 2:
                weight = weight[1]
            weight = torch.tensor(weight).float()
        self.weight = weight

    def forward(self, gt, logits, reduction='mean'):
        """
        Computes the weighted binary cross-entropy loss.
        :param gt: a tensor of shape [B, 1, H, W].
        :param logits: a tensor of shape [B, 1, H, W]. Corresponds to
        :param reduction: same as F.binary_cross_entropy_with_logits
        :return: bce_loss: the weighted binary cross-entropy loss.
        """
        num_class = logits.shape[1]
        assert num_class <= 2, "For class num larger than 2, use CrossEntropy instead"
        if self.weight is not None:
            weight = self.weight.cuda()
        else:
            weight = None
        if num_class == 2:
            gt = torch.eye(2)[gt.squeeze(1).long()].cuda()  # B, H, W, 2
            gt = gt.permute(0, 3, 1, 2).contiguous()  # B, 2, H, W

        bce_loss = F.binary_cross_entropy_with_logits(
            logits.float(),
            gt.float(),
            reduction=reduction,
            pos_weight=weight
        )

        return bce_loss


class BceWithLogDiceLoss(nn.Module):
    """
    bce loss - ln(dice) for segmentation
    :param smooth: smooth value for fraction
    :param class_weight: class weight for both bce loss and dice loss
    :param bce_weight: result is bce_loss * bce_weight + dice_loss
    """
    def __init__(self, smooth=1e-7, class_weight=None, bce_weight=2.):
        super(BceWithLogDiceLoss, self).__init__()

        self.bce_weight = (torch.tensor([bce_weight]) / (bce_weight + 1)).float()
        self.dice_weight = (torch.tensor([1.]) / (bce_weight + 1)).float()
        self.dice_loss = DiceLossV1(smooth=smooth, weight=class_weight)
        self.bce_loss = BceLoss(weight=class_weight)

    def forward(self, gt, logits):
        bce_loss = self.bce_loss(gt, logits, reduction='none').cuda()  # b, c, w, h
        dice_coff = self.dice_loss(gt, logits,  reduction='none').cuda()  # b

        bce_loss = bce_loss.mean(dim=(1, 2, 3))
        dice_loss = -torch.log(dice_coff)

        loss = bce_loss * 3 + dice_loss * 1
        loss = loss.mean()

        return loss





import torch.nn as nn
import torch


class DiceLoss(nn.Module):

    def __init__(self):
        super(DiceLoss, self).__init__()
        self.smooth = 1.0

    def forward(self, y_pred, y_true):
        assert y_pred.size() == y_true.size()
        y_pred = y_pred[:, 0].contiguous().view(-1)
        y_true = y_true[:, 0].contiguous().view(-1)

        intersection = (y_pred * y_true).sum()
        dsc = (2. * intersection + self.smooth) / (y_pred.sum() + y_true.sum() + self.smooth)

        return 1. - dsc


import numpy
import torch
import torch.nn as nn
import torch.nn.functional as F


class IoULoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(IoULoss, self).__init__()

    def forward(self, inputs, targets, smooth=1):
        # comment out if your model contains a sigmoid or equivalent activation layer
        inputs = F.sigmoid(inputs)

        # flatten label and prediction tensors
        inputs = inputs.view(-1)
        targets = targets.view(-1)

        # intersection is equivalent to True Positive count
        # union is the mutually inclusive area of all labels & predictions
        intersection = (inputs * targets).sum()
        total = (inputs + targets).sum()
        union = total - intersection

        IoU = (intersection + smooth) / (union + smooth)

        return 1 - IoU



class Camel_Loss(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss().cuda()

    def forward(self, input, target):

        sm = torch.softmax(input, dim=-1).cuda()
        sm_dim_1 = sm[:, 1]
        sm_dim_1 = sm_dim_1.flatten()

        idex_1 = []
        idex_0 = []
        Batchsize = target.shape[0]
        sep = int(input.shape[0] / Batchsize)

        for b in range(0, Batchsize):

            sample_ratio = 1
            num_1 = int(np.ceil(sample_ratio * sm_dim_1.shape[0] / Batchsize))
            num_1 = max(1, num_1)
            idex_1_sep = (torch.argsort(sm_dim_1[b * sep:(b + 1) * sep]) + (b * sep)).tolist()
            idex_1_sep.reverse()

            if sample_ratio >= 0:
                idex_1.extend(idex_1_sep[:num_1])
            else:
                idex_0.extend(idex_1_sep)

        result_id_0 = torch.tensor(idex_0, dtype=torch.int64).cuda()
        result_id_1 = torch.tensor(idex_1, dtype=torch.int64).cuda()

        label = torch.zeros(size=(result_id_0.shape[0] + result_id_1.shape[0], 1), dtype=torch.int64).cuda()
        label[result_id_0.shape[0]:] = 1
        label = label.view(-1)

        logits_00 = torch.gather(input=input[:, 0], dim=0, index=result_id_0).cuda()
        logits_01 = torch.gather(input=input[:, 1], dim=0, index=result_id_0).cuda()
        logits_0 = torch.stack([logits_00, logits_01], dim=1).cuda()

        logits_10 = torch.gather(input=input[:, 0], dim=0, index=result_id_1).cuda()
        logits_11 = torch.gather(input=input[:, 1], dim=0, index=result_id_1).cuda()
        logits_1 = torch.stack([logits_10, logits_11], dim=1).cuda()
        logits = torch.cat([logits_0, logits_1], dim=0)

        loss = self.ce_loss(logits, label)

        return loss



class DINOLoss(nn.Module):
    def __init__(self, out_dim, ncrops, teacher_temp=0.04, student_temp=0.1, center_momentum=0.9):
        super().__init__()
        self.student_temp = student_temp
        self.teacher_temp = teacher_temp
        self.center_momentum = center_momentum
        self.ncrops = ncrops
        self.register_buffer("center", torch.zeros(1, out_dim))


    def forward(self, student_output, teacher_output):
        """
        Cross-entropy between softmax outputs of the teacher and student networks.
        """
        student_out = student_output / self.student_temp
        student_out = student_out.chunk(self.ncrops)

        teacher_out = F.softmax((teacher_output - self.center) / self.teacher_temp, dim=-1)
        teacher_out = teacher_out.detach().chunk(2)

        total_loss = 0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_out):
            for v in range(len(student_out)):
                if v == iq:
                    continue
                loss = torch.sum(-q * F.log_softmax(student_out[v], dim=-1), dim=-1)
                total_loss += loss.mean()
                n_loss_terms += 1
        total_loss /= n_loss_terms
        self.update_center(teacher_output)
        return total_loss

    @torch.no_grad()
    def update_center(self, teacher_output):
        """
        Update center used for teacher output.
        """
        batch_center = torch.sum(teacher_output, dim=0, keepdim=True)
        batch_center = batch_center / (len(teacher_output))

        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)


class KoLeoLoss(nn.Module):
    """Kozachenko-Leonenko entropic loss regularizer from Sablayrolles et al. - 2018 - Spreading vectors for similarity search"""

    def __init__(self):
        super().__init__()
        self.pdist = nn.PairwiseDistance(2, eps=1e-8)

    def pairwise_NNs_inner(self, x):
        """
        Pairwise nearest neighbors for L2-normalized vectors.
        Uses Torch rather than Faiss to remain on GPU.
        """
        dots = torch.mm(x, x.t())
        n = x.shape[0]
        dots.view(-1)[:: (n + 1)].fill_(-1)
        _, I = torch.max(dots, dim=1)
        return I

    def forward(self, student_output, eps=1e-8):
        """
        Args:
            student_output (BxD): backbone output of student
        """
        with torch.cuda.amp.autocast(enabled=False):
            student_output = F.normalize(student_output, eps=eps, p=2, dim=-1)
            I = self.pairwise_NNs_inner(student_output)
            distances = self.pdist(student_output, student_output[I])
            loss = -torch.log(distances + eps).mean()
        return loss


class DINO_with_KoLeo_Loss(nn.Module):
    def __init__(self, out_dim, ncrops, teacher_temp=0.04, student_temp=0.1, center_momentum=0.9, centering='centering', use_KoLeoLoss=True):
        super().__init__()
        self.student_temp = student_temp
        self.teacher_temp = teacher_temp
        self.center_momentum = center_momentum
        self.n_global_crops = 2
        self.n_local_crops = ncrops - self.n_global_crops
        self.ncrops = ncrops
        self.register_buffer("center", torch.zeros(1, out_dim))
        self.updated = True
        self.reduce_handle = None
        self.len_teacher_output = None
        self.async_batch_center = None
        self.dino_loss_weight = 1.0
        self.koleo_loss_weight = 0.1
        self.centering = centering
        self.koleo_loss = KoLeoLoss()
        self.do_koleo = use_KoLeoLoss


    def forward(self, student_output, teacher_output, student_global_cls_tokens):
        """
        Cross-entropy between softmax outputs of the teacher and student networks.
        teacher_output = teacher_cls_tokens_after_head
        """
        loss_accumulator = 0
        n_local_crops_loss_terms = max(self.n_local_crops * self.n_global_crops, 1)
        n_global_crops_loss_terms = (self.n_global_crops - 1) * self.n_global_crops
        cls_token_num = teacher_output.shape[0]
        if self.centering == 'centering':
            self.apply_center_update()
            teacher_output = F.softmax((teacher_output - self.center) / self.teacher_temp, dim=-1)
            teacher_output = teacher_output.view(self.n_global_crops, -1, *teacher_output.shape[1:])
            self.reduce_center_update(teacher_output)
        elif self.centering == 'sinkhorn_knopp':
            teacher_output = self.sinkhorn_knopp_teacher(teacher_output, teacher_temp=self.teacher_temp)
            teacher_output = teacher_output.view(self.n_global_crops, -1, *teacher_output.shape[1:])

        student_local_cls_tokens_after_head = student_output[cls_token_num:]
        student_global_cls_tokens_after_head = student_output[:cls_token_num]

        if self.n_local_crops > 0:
            dino_local_crops_loss = self.dino_loss(
                student_output_list=student_local_cls_tokens_after_head.chunk(self.n_local_crops),
                teacher_out_softmaxed_centered_list=teacher_output,
            ) / (n_global_crops_loss_terms + n_local_crops_loss_terms)

            loss_accumulator += self.dino_loss_weight * dino_local_crops_loss

        loss_scales = 2
        dino_global_crops_loss = (
                self.dino_loss(
                    student_output_list=[student_global_cls_tokens_after_head],
                    teacher_out_softmaxed_centered_list=[
                        teacher_output.flatten(0, 1)
                    ],
                )
                * loss_scales
                / (n_global_crops_loss_terms + n_local_crops_loss_terms)
            )
        loss_accumulator += self.dino_loss_weight * dino_global_crops_loss

        if self.do_koleo:
            student_cls_tokens = student_global_cls_tokens
            koleo_loss = self.koleo_loss_weight * sum(
                    self.koleo_loss(p) for p in student_cls_tokens.chunk(2)
                )
            loss_accumulator += koleo_loss

        return loss_accumulator


    def dino_loss(self, student_output_list, teacher_out_softmaxed_centered_list):
        total_loss = 0
        for s in student_output_list:
            lsm = F.log_softmax(s / self.student_temp, dim=-1)
            for t in teacher_out_softmaxed_centered_list:
                loss = torch.sum(t * lsm, dim=-1)
                total_loss -= loss.mean()
        return total_loss

    @torch.no_grad()
    def reduce_center_update(self, teacher_output):
        self.updated = False
        self.len_teacher_output = len(teacher_output)
        self.async_batch_center = torch.sum(teacher_output, dim=0, keepdim=True)
        if dist.is_initialized():
            self.reduce_handle = dist.all_reduce(self.async_batch_center, async_op=True)

    @torch.no_grad()
    def apply_center_update(self):
        if self.updated is False:
            world_size = dist.get_world_size() if dist.is_initialized() else 1
            if self.reduce_handle is not None:
                self.reduce_handle.wait()
            _t = self.async_batch_center / (self.len_teacher_output * world_size)
            self.center = self.center * self.center_momentum + _t * (1 - self.center_momentum)
            self.updated = True

    @torch.no_grad()
    def sinkhorn_knopp_teacher(self, teacher_output, teacher_temp, n_iterations=3):
        teacher_output = teacher_output.float()
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        Q = torch.exp(teacher_output / teacher_temp).t()
        B = Q.shape[1] * world_size
        K = Q.shape[0]

        sum_Q = torch.sum(Q)
        if dist.is_initialized():
            dist.all_reduce(sum_Q)
        Q /= sum_Q

        for it in range(n_iterations):
            sum_of_rows = torch.sum(Q, dim=1, keepdim=True)
            if dist.is_initialized():
                dist.all_reduce(sum_of_rows)
            Q /= sum_of_rows
            Q /= K

            Q /= torch.sum(Q, dim=0, keepdim=True)
            Q /= B

        Q *= B
        return Q.t()


class iBOTLoss(nn.Module):
    def __init__(self, patch_out_dim, student_temp=0.1, teacher_temp=0.04, center_momentum2=0.9):
        super().__init__()
        self.student_temp = student_temp
        self.center_momentum2 = center_momentum2
        self.register_buffer("center2", torch.zeros(1, 1, patch_out_dim).cuda())
        self.teacher_temp = teacher_temp

    def forward(self, student_patch, teacher_patch, mask):
        """
        Cross-entropy between softmax outputs of the teacher and student networks.
        """
        student_patch_c = student_patch / self.student_temp

        teacher_patch_c = F.softmax((teacher_patch - self.center2) / self.teacher_temp, dim=-1)

        loss = torch.sum(-teacher_patch_c * F.log_softmax(student_patch_c, dim=-1), dim=-1)
        loss = torch.sum(loss * mask.float(), dim=-1) / mask.sum(dim=-1).clamp(min=1.0)

        return loss.mean()

    @torch.no_grad()
    def update_center(self, teacher_patch):
        """
        Update center used for teacher output.
        """
        patch_center = torch.sum(teacher_patch.mean(1), dim=0, keepdim=True)
        patch_center = patch_center / (len(teacher_patch) * 1)
        self.center2 = self.center2 * self.center_momentum2 + patch_center * (1 - self.center_momentum2)


class Dinov2_Loss(nn.Module):
    def __init__(self, patch_out_dim=1024,
                 dino_head_dim=65536,
                 student_temp=0.1,
                 teacher_temp=0.04,
                 center_momentum=0.9,
                 local_crops_number=10,
                 centering='sinkhorn_knopp',
                 use_KoLeoLoss=True,
                 use_iBOTLoss=True,
                 dino_weight=1.0,
                 ibot_weight=1.0):
        super(Dinov2_Loss, self).__init__()

        self.iBOT = iBOTLoss(patch_out_dim=patch_out_dim, student_temp=student_temp, teacher_temp=teacher_temp, center_momentum2=center_momentum)

        self.Dino = DINO_with_KoLeo_Loss(out_dim=dino_head_dim,
                         ncrops=2 + local_crops_number,
                         teacher_temp=teacher_temp,
                         student_temp=student_temp,
                         center_momentum=center_momentum,
                         centering=centering,
                         use_KoLeoLoss=use_KoLeoLoss)

        self.dino_weight = dino_weight
        self.ibot_weight = ibot_weight
        self.use_iBOTLoss = use_iBOTLoss

    def forward(self, student_output, teacher_output, student_global_cls_tokens, student_patch, teacher_patch, mask):
        loss1 = 0
        loss2 = 0
        if self.use_iBOTLoss:
            if student_output is None:
                loss2 = self.iBOT(student_patch, teacher_patch, mask) * self.ibot_weight
            else:
                loss1 = self.Dino(student_output, teacher_output, student_global_cls_tokens) * self.dino_weight
        else:
            loss1 = self.Dino(student_output, teacher_output, student_global_cls_tokens) * self.dino_weight

        return loss1 + loss2


class DiceLoss_with_classification(nn.Module):
    def __init__(self, smooth=1e-5, ignore_index=None):
        super(DiceLoss_with_classification, self).__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, input, target):
        input = input.permute(0, 2, 3, 1).contiguous().view(-1, input.size(1))
        target = target.view(-1)

        if self.ignore_index is not None:
            valid_mask = target != self.ignore_index
            input = input[valid_mask]
            target = target[valid_mask]

        target_one_hot = F.one_hot(target, num_classes=input.size(1)).float()

        intersection = (input * target_one_hot).sum(dim=0)
        union = (input + target_one_hot).sum(dim=0)
        dice = (2. * intersection + self.smooth) / (union + self.smooth)

        dice = dice[1:] if self.ignore_index == 0 else dice
        dice_loss = 1 - dice.mean()

        return dice_loss



class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2, weight=None, ignore_index=None, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.weight = weight
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.num_classes = None

        if alpha is None:
            self.alpha = None
        else:
            self.alpha = torch.tensor(alpha).to('cpu')

    def forward(self, inputs, targets):
        num_classes = inputs.size(1)
        device = inputs.device

        if self.num_classes is None:
            self.num_classes = num_classes
        if self.alpha is None:
            self.alpha = torch.ones(self.num_classes).to(device)
        else:
            assert len(self.alpha) == num_classes, "Alpha length must match number of classes"
            self.alpha = self.alpha.to(device)

        if self.ignore_index is None:
            ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.weight)
        else:
            ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.weight, ignore_index=self.ignore_index)

        probs = F.softmax(inputs, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=num_classes).float().to(device)

        if targets_one_hot.dim() == 4:
            targets_one_hot = targets_one_hot.permute(0, 3, 1, 2)

        pt = (probs * targets_one_hot).sum(dim=1)

        if targets_one_hot.dim() == 4:
            targets = targets.view(-1).to(device)

        alpha_t = self.alpha.gather(0, targets)

        if targets_one_hot.dim() == 4:
            alpha_t = alpha_t.view_as(ce_loss)

        focal_loss = alpha_t * (1 - pt)**self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class Focal_with_Dice_loss(nn.Module):
    def __init__(self, focal_weight=5.0, dice_weight=1.0, ignore_index=0, alpha=1, gamma=2):
        super(Focal_with_Dice_loss, self).__init__()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma, ignore_index=ignore_index)
        self.dice_loss = DiceLoss_with_classification(ignore_index=ignore_index)

    def forward(self, output, target):
        focal_loss = self.focal_loss(output, target)
        dice_loss = self.dice_loss(output, target)

        return self.focal_weight * focal_loss + self.dice_weight * dice_loss


class Ce_with_Dice_loss(nn.Module):
    def __init__(self, ce_weight=3.0, dice_weight=1.0, ignore_index=0):
        super(Ce_with_Dice_loss, self).__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce_loss = nn.CrossEntropyLoss(weight=None, ignore_index=ignore_index)
        self.dice_loss = DiceLoss_with_classification(ignore_index=ignore_index)

    def forward(self, output, target):
        ce_loss = self.ce_loss(output, target)
        dice_loss = self.dice_loss(output, target)

        return self.ce_weight * ce_loss + self.dice_weight * dice_loss
