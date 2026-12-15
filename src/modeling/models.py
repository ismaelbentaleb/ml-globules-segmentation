"""Segmentation model factory wrapping segmentation_models_pytorch."""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch.nn as nn

ARCHITECTURES = {
    "Unet": smp.Unet,
    "DeepLabV3Plus": smp.DeepLabV3Plus,
}


def build_model(
    arch: str,
    encoder: str,
    encoder_weights: str | None = "imagenet",
    in_channels: int = 3,
    classes: int = 1,
) -> nn.Module:
    """Instantiate a binary segmentation model returning raw logits."""
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unsupported architecture '{arch}'. Choose from {sorted(ARCHITECTURES)}.")
    return ARCHITECTURES[arch](
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
        activation=None,
    )
