import torch
import torch.nn.functional as F

def extract_boundaries(mask, kernel_size=5):
    """Extract soft boundaries using morphological gradient."""
    pad = kernel_size // 2
    dilated = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=pad)
    eroded = -F.max_pool2d(-mask, kernel_size=kernel_size, stride=1, padding=pad)
    return dilated - eroded


def boundary_dice_loss(pred, mask, kernel_size=5):
    pred = torch.sigmoid(pred)
    pred_b = extract_boundaries(pred, kernel_size=kernel_size)
    mask_b = extract_boundaries(mask, kernel_size=kernel_size)
    inter = (pred_b * mask_b).sum(dim=(2, 3))
    union = (pred_b + mask_b).sum(dim=(2, 3))
    dice = 1 - (2.0 * inter + 1.0) / (union + 1.0)
    return dice.mean()


def hybrid_e_loss(pred, mask):
    """
    Introduction: 
        Hybrid Eloss
    Paramaters:
        :param pred:
        :param mask:
        :return:
    Usage:
        loss = hybrid_e_loss(prediction_map, gt_mask)
        loss.backward()
    """
    # adaptive weighting masks
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)

    # weighted binary cross entropy loss function
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = ((weit * wbce).sum(dim=(2, 3)) + 1e-8) / (weit.sum(dim=(2, 3)) + 1e-8)

    # weighted e loss function
    pred = torch.sigmoid(pred)
    mpred = pred.mean(dim=(2, 3)).view(pred.shape[0], pred.shape[1], 1, 1).repeat(1, 1, pred.shape[2], pred.shape[3])
    phiFM = pred - mpred

    mmask = mask.mean(dim=(2, 3)).view(mask.shape[0], mask.shape[1], 1, 1).repeat(1, 1, mask.shape[2], mask.shape[3])
    phiGT = mask - mmask

    EFM = (2.0 * phiFM * phiGT + 1e-8) / (phiFM * phiFM + phiGT * phiGT + 1e-8)
    QFM = (1 + EFM) * (1 + EFM) / 4.0
    eloss = 1.0 - QFM.mean(dim=(2, 3))

    # weighted iou loss function
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1.0 - (inter + 1 + 1e-8) / (union - inter + 1 + 1e-8)

    b_loss = boundary_dice_loss(pred, mask)
    return (wbce + eloss + wiou).mean() + b_loss
