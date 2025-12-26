import torch
import numpy as np
import pandas as pd
import torch.nn.functional as f
import torch.nn.functional as F


def channel_pooling(input_tensor, output_channels=12, pooling_mode='max'):

    B, C, W, H = input_tensor.size()

    num_groups = (C + output_channels - 1) // output_channels

    padding_size = num_groups * output_channels - C
    padded_input = torch.nn.functional.pad(input_tensor, (0, 0, 0, 0, 0, padding_size), "constant", 0)

    reshaped_input = padded_input.view(B, num_groups, output_channels, W, H)

    if pooling_mode == 'max':
        pooled_output, _ = torch.max(reshaped_input, dim=1)
    elif pooling_mode == 'mean':
        pooled_output = torch.mean(reshaped_input, dim=1)

    return pooled_output

def slice_image_step(img, patch_size=256, step=128):

    """
    step is the stride
    Split large image (2048x2048) into patches of size step x step
    """
    B, C, W, H = img.shape
    imglist = []
    for b in range(B):
        for x in range(0, W - patch_size + 1, step):
            for y in range(0, H - patch_size + 1, step):
               imglist.append(img[b, :, x:x + patch_size, y:y + patch_size])
    img = torch.stack(imglist, dim=0)
    return img


def slice_image(img, patch_size=256):
    """
    Split large image (2048x2048) into patches of size 128x128
    Input: B*3*2048*2048
    Output: (B*64)*3*256*256
    """

    img = torch.split(img, split_size_or_sections=patch_size, dim=2)
    img = torch.cat(img, dim=3)
    img = torch.split(img, split_size_or_sections=patch_size, dim=3)
    img = torch.stack(img, dim=1)
    B, N, C, W, H = img.shape
    img = img.contiguous().view(-1, C, W, H)
    return img


def merge_image_step(img, heatmap, patch_size=256, step=128):
    """
    Merge 128x128 patches back into 2048x2048
    Input: B*256*3*128*128
    Output: B*3*2048*2048
    """
    B, C, W, H = heatmap.shape
    num = 0
    for b in range(B):
        for x in range(0, W - patch_size + 1, step):
            for y in range(0, H - patch_size + 1, step):
                heatmap[b, :, x:x + patch_size, y:y + patch_size] += img[num] / 4
                num += 1
    heatmap[:, :, 0:step, :] = heatmap[:, :, 0:step, :] * 2
    heatmap[:, :, -step:, :] = heatmap[:, :, -step:, :] * 2
    heatmap[:, :, :, 0:step] = heatmap[:, :, :, 0:step] * 2
    heatmap[:, :, :, -step:] = heatmap[:, :, :, -step:] * 2
    return heatmap


def merge_image(image, input_size=256, orginal_size=2048):
    """
    Merge 128x128 patches back into 2048x2048
    Input: B*256*3*128*128
    Output: B*3*2048*2048
    """
    B = int(image.shape[0] / (orginal_size / input_size) ** 2)
    out = torch.zeros(size=(B, image.shape[1], orginal_size, orginal_size), dtype=image.dtype).to(device=image.device)
    for i in range(0, B):
        img = image[i * int((orginal_size / input_size) ** 2): (i + 1) * int((orginal_size / input_size) ** 2), :]
        img = torch.split(img, split_size_or_sections=1, dim=0)
        img = torch.cat(img, dim=-1)
        img = torch.split(img, split_size_or_sections=orginal_size, dim=-1)
        img = torch.cat(img, dim=-2)
        img = img.view(1, -1, orginal_size, orginal_size)
        out[i, :] = img
    return out

def get_lossid_and_labels(sm_0, sm_1, logits_0, logits_1, Batchsize, rate=None, cuda=None):
    """
    Input:
    sm_0: (B*256)*2
    sm_1: (B*256)*2
    logits_0: (B*256)*2
    logits_1: (B*256)*2
    Intermediate variables:
    result_id_0: (B*patch_num), all normal image indices
    result_id_1: (B*patch_num*sample_ratio), top 10% cancer image indices
    Output:
    label: (B*patch_num+B*patch_num*sample_ratio),
    logits_0: (B*256)*2
    logits_1: (B*256)*2
    """

    sm_1_dim_1 = sm_1[:, 1]
    sm_1_dim_1 = sm_1_dim_1.flatten()

    if Batchsize == 1:
        if rate is None:
            sample_ratio = 0.1
        else:
            sample_ratio = float(rate)

        num_1 = int(np.ceil(sample_ratio * sm_1_dim_1.shape[0])) - 1
        num_1 = max(1, num_1)

        idex_1 = torch.argsort(sm_1_dim_1).tolist()
        idex_1.reverse()
        idex_1 = idex_1[:num_1]
    else:

        idex_1 = []
        sep = int(sm_1_dim_1.shape[0] / Batchsize)

        for b in range(0, Batchsize):
            if rate is None:
                sample_ratio = 0.1
            else:
                sample_ratio = float(rate[b])

            num_1 = int(np.ceil(sample_ratio * sm_1_dim_1.shape[0] / Batchsize))
            num_1 = max(1, num_1)
            idex_1_sep = torch.argsort(sm_1_dim_1[b * sep:(b + 1) * sep]).tolist()
            idex_1_sep.reverse()
            idex_1.extend(idex_1_sep[:num_1])
    if cuda is None:
        result_id_0 = torch.range(start=0, end=sm_0.shape[0] - 1, dtype=torch.int64).cuda()
        result_id_1 = torch.tensor(idex_1, dtype=torch.int64).cuda()

        label = torch.zeros(size=(result_id_0.shape[0] + result_id_1.shape[0], 1), dtype=torch.int64).cuda()
        label[result_id_0.shape[0]:] = 1
        label = label.view(-1)
    else:
        result_id_0 = torch.range(start=0, end=sm_0.shape[0] - 1, dtype=torch.int64).cuda(cuda)
        result_id_1 = torch.tensor(idex_1, dtype=torch.int64).cuda(cuda)

        label = torch.zeros(size=(result_id_0.shape[0] + result_id_1.shape[0], 1), dtype=torch.int64).cuda(cuda)
        label[result_id_0.shape[0]:] = 1
        label = label.view(-1)

    logits_00 = torch.gather(input=logits_0[:, 0], dim=0, index=result_id_0)
    logits_01 = torch.gather(input=logits_0[:, 1], dim=0, index=result_id_0)
    logits_0 = torch.stack([logits_00, logits_01], dim=1)

    logits_10 = torch.gather(input=logits_1[:, 0], dim=0, index=result_id_1)
    logits_11 = torch.gather(input=logits_1[:, 1], dim=0, index=result_id_1)
    logits_1 = torch.stack([logits_10, logits_11], dim=1)

    return logits_0, logits_1, label


def Dice(y_pred, y_true):

    smooth = 1e-9
    y_pred = y_pred.contiguous().view(-1)
    y_true = y_true.contiguous().view(-1)

    intersection = (y_pred * y_true).sum()
    dsc = (2. * intersection + smooth) / (y_pred.sum() + y_true.sum() + smooth)

    iou = (intersection + smooth) / ((y_pred + y_true).sum() - intersection + smooth)

    return dsc, iou


def multiclassification_dice_with_iou(y_true, y_pred, num_classes=6, ignore_index=0):
    '''
    Example usage:
    y_true = [0, 1, 2, 3, 4, 5, 0, 5]
    y_pred = [1, 1, 2, 3, 4, 6, 1, 5]

    dice, iou, accuracy, mean_dice, mean_iou = calculate_metrics(y_true, y_pred)

    print(f"DICE Scores: {dice}")
    print(f"IOU Scores: {iou}")
    print(f"Accuracy: {accuracy}")
    print(f"Mean DICE: {mean_dice}")
    print(f"Mean IOU: {mean_iou}")
    '''

    y_true = torch.tensor(y_true, dtype=torch.long)
    y_pred = torch.tensor(y_pred, dtype=torch.long)

    dice_scores = {i: 0 for i in range(1, num_classes)}
    iou_scores = {i: 0 for i in range(1, num_classes)}
    total_correct = 0
    total_elements = 0

    valid_mask = (y_true != ignore_index)
    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]

    for cls in range(1, num_classes):
        tp = (y_true == cls) & (y_pred == cls)
        fp = (y_true != cls) & (y_pred == cls)
        fn = (y_true == cls) & (y_pred != cls)

        if tp.sum() > 0:
            dice_scores[cls] = 2 * tp.float().sum() / (2 * tp.float().sum() + fp.float().sum() + fn.float().sum())
            iou_scores[cls] = tp.float().sum() / (tp.float().sum() + fp.float().sum() + fn.float().sum())
        else:
            dice_scores[cls] = 0.0
            iou_scores[cls] = 0.0

        correct = tp.sum().item()
        total_correct += correct
        total_elements += (y_true == cls).sum().item()

    mean_dice = sum(dice_scores.values()) / len(dice_scores) if dice_scores else 0.0
    mean_iou = sum(iou_scores.values()) / len(iou_scores) if iou_scores else 0.0

    if total_elements > 0:
        accuracy = total_correct / total_elements
    else:
        accuracy = 0.0

    return dice_scores, iou_scores, torch.tensor(accuracy), torch.tensor(mean_dice), torch.tensor(mean_iou)





def load_clinical_features(data_path,onehot_index=57, columns=[1, 13], label_columns=16,Pathology_columns=0):

    if 'csv' in data_path:
        data = np.array(pd.read_csv(data_path))
    elif 'xlsx' in data_path:
        data = np.array(pd.read_excel(data_path))
    else:
        print('Format not supported, please input csv or xlsx')

    '''
    Input format with header, last three rows are onehot, max, min
    Test set max, min should come from training set
    onehot_index: which row is onehot
    columns: columns from 0-K, remember range characteristic +1
    label_columns: K column is label
    index_columns: pathology number column
    '''
    onehot_label = data[onehot_index, :]
    max_label = data[onehot_index + 1, :]
    min_label = data[onehot_index + 2, :]

    for y in range(columns[0], columns[1]):
        if onehot_label[y] == 1:
            out = torch.from_numpy(data[0:onehot_index, y].astype(float)).to(torch.int64)
            out = f.one_hot(out, max_label[y] + 1)
        else:
            out = torch.from_numpy(data[0:onehot_index, y].astype(float))
            out = ((out - min_label[y]) / (max_label[y] - min_label[y])).view(-1, 1)
        if y == columns[0]:
            feature = out
        else:
            feature = torch.cat([feature, out], dim=-1)

    Pathology_number = data[0:onehot_index, Pathology_columns]
    Pathology_number = Pathology_number.tolist()

    feature = feature.numpy().tolist()

    return feature, Pathology_number




import torch
from sklearn.metrics import jaccard_score


def dice_coefficient(pred, target, num_classes, ignore_index=0):
    smooth = 1e-5

    assert pred.dim() == 3 and target.dim() == 3, "pred and target should both be 3D tensors."

    mask = target != ignore_index
    pred = pred[mask]
    target = target[mask]

    pred_one_hot = F.one_hot(pred.long(), num_classes).view(-1, num_classes)
    target_one_hot = F.one_hot(target.long(), num_classes).view(-1, num_classes)

    dice_scores = []

    for class_idx in range(num_classes):
        if class_idx == ignore_index:
            continue

        pred_class = pred_one_hot[:, class_idx]
        target_class = target_one_hot[:, class_idx]

        intersection = (pred_class * target_class).sum()
        union = pred_class.sum() + target_class.sum()

        dice = (2. * intersection + smooth) / (union + smooth)
        dice_scores.append(dice.item())

    return dice_scores

def iou_coefficient(pred, target, num_classes, ignore_index=0):
    smooth = 1e-5

    assert pred.dim() == 3 and target.dim() == 3, "pred and target should both be 3D tensors."

    mask = target != ignore_index
    pred = pred[mask]
    target = target[mask]

    pred_one_hot = F.one_hot(pred.long(), num_classes).view(-1, num_classes)
    target_one_hot = F.one_hot(target.long(), num_classes).view(-1, num_classes)

    iou_scores = []

    for class_idx in range(num_classes):
        if class_idx == ignore_index:
            continue

        pred_class = pred_one_hot[:, class_idx]
        target_class = target_one_hot[:, class_idx]

        intersection = (pred_class * target_class).sum()
        union = pred_class.sum() + target_class.sum() - intersection

        iou = (intersection + smooth) / (union + smooth)
        iou_scores.append(iou.item())

    return iou_scores