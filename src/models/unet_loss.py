"""Masked binary cross-entropy plus soft Dice for U-Net training."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class MaskedDiceBCELoss(nn.Module):
    """Combine mean BCE and batch-pooled soft Dice on valid pixels only.

    All inputs have shape (N,1,H,W). logits are raw model outputs; target is
    binary on valid pixels; valid_mask is boolean and comes from UNetPatchDataset.
    Raw target 255 is excluded even if mistakenly marked valid in the mask.
    Invalid entries never enter either loss or receive a direct loss gradient.

    Dice pools valid pixels across the batch (not a mean of patch Dice scores).
    A smoothing constant handles batches without positive labels. An entirely
    ignored batch returns a differentiable zero; training should skip its
    optimizer step, since momentum/weight decay could otherwise update weights.
    """

    def __init__(self, bce_weight=0.5, smooth=1.0):
        super().__init__()
        if not math.isfinite(bce_weight) or not 0 <= bce_weight <= 1:
            raise ValueError('bce_weight must be between 0 and 1.')
        if not math.isfinite(smooth) or smooth <= 0:
            raise ValueError('smooth must be finite and positive.')
        self.bce_weight = bce_weight
        self.smooth = smooth

    def forward(self, logits, target, valid_mask):
        if logits.shape != target.shape or logits.shape != valid_mask.shape:
            raise ValueError('Logits, target and mask must have the same shape.')
        if logits.ndim != 4 or logits.shape[1] != 1:
            raise ValueError('Expected (N,1,H,W) tensors.')
        if valid_mask.dtype != torch.bool:
            raise ValueError('valid_mask must be boolean.')
        if logits.device != target.device or logits.device != valid_mask.device:
            raise ValueError('All loss inputs must be on the same device.')
        mask = valid_mask & (target != 255)
        # Index before arithmetic: multiplying a NaN by zero would still be NaN.
        scores = logits[mask].float()
        truth = target[mask].float()
        if scores.numel() == 0:
            return scores.sum()
        if not torch.isfinite(scores).all() or not torch.isfinite(truth).all():
            raise ValueError('Valid logits and targets must be finite.')
        if not ((truth == 0) | (truth == 1)).all():
            raise ValueError('Valid targets must be binary.')
        bce = F.binary_cross_entropy_with_logits(scores, truth, reduction='mean')
        probabilities = torch.sigmoid(scores)
        intersection = (probabilities * truth).sum()
        dice = (2 * intersection + self.smooth) / (
            probabilities.sum() + truth.sum() + self.smooth
        )
        return self.bce_weight * bce + (1 - self.bce_weight) * (1 - dice)
