"""Composite binary segmentation losses: BCE+Dice and BCE+Tversky."""

from __future__ import annotations

from typing import Callable

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


def build_loss(loss_name: str) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Return a loss callable ``(logits, targets) -> scalar tensor``."""
    bce = nn.BCEWithLogitsLoss()

    if loss_name == "bce_dice":
        dice = smp.losses.DiceLoss(mode="binary", from_logits=True)
        return lambda logits, targets: 0.5 * bce(logits, targets) + 0.5 * dice(logits, targets)

    if loss_name == "bce_tversky":
        # alpha > beta penalizes false positives more heavily than false negatives.
        tversky = smp.losses.TverskyLoss(mode="binary", from_logits=True, alpha=0.7, beta=0.3)
        return lambda logits, targets: 0.3 * bce(logits, targets) + 0.7 * tversky(logits, targets)

    raise ValueError(f"Unsupported loss '{loss_name}'. Expected 'bce_dice' or 'bce_tversky'.")
