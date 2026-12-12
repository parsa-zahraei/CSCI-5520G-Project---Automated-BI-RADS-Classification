"""Explicit objectives; the historical hybrid implementation remains available."""
import torch
import torch.nn.functional as F


def ce_dice_v1(logits, target, smoothing=1e-6):
    """Unweighted two-class CE + mean per-image foreground soft Dice loss.

    logits Bx2xHxW, target BxHxW with integer values 0/1. Dice reduces H and W,
    not the batch axis. Equal component weights; smoothing in numerator and
    denominator defines the empty-foreground limit. No head/architecture change.
    """
    if logits.ndim != 4 or logits.shape[1] != 2 or target.shape != logits.shape[:1]+logits.shape[2:]:
        raise ValueError('Expected Bx2xHxW logits and BxHxW targets')
    ce = F.cross_entropy(logits, target.long())
    probability = logits.float().softmax(dim=1)[:, 1]
    foreground = target.float()
    intersection = (probability*foreground).sum(dim=(1, 2))
    cardinality = probability.sum(dim=(1, 2))+foreground.sum(dim=(1, 2))
    dice = (2*intersection+smoothing)/(cardinality+smoothing)
    return ce+(1-dice).mean()


def objective(logits, target, device, name):
    if name == 'ce_dice_v1':
        return ce_dice_v1(logits, target)
    if name == 'legacy_hybrid':
        from util.losses import hybrid_loss
        return hybrid_loss((logits,), target, device)
    raise ValueError(f'Unknown loss: {name}')
