"""Evaluation metrics, connected-component post-processing, and threshold calibration."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

DEFAULT_THRESHOLDS = tuple(round(float(t), 2) for t in np.arange(0.35, 0.76, 0.05))
DEFAULT_MIN_AREAS = (0, 25, 50)


def filter_small_components(binary_mask: np.ndarray, min_area: int) -> np.ndarray:
    """Remove 8-connected foreground components smaller than ``min_area`` pixels."""
    if min_area <= 0 or binary_mask.sum() == 0:
        return binary_mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    cleaned = np.zeros_like(binary_mask)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == lbl] = 1
    return cleaned


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: str | torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference over ``loader`` and return ``(sigmoid_probs, gt_masks)``."""
    model.eval()
    all_probs, all_masks = [], []
    for imgs, masks, _, _ in loader:
        imgs = imgs.to(device)
        probs = torch.sigmoid(model(imgs)).cpu().numpy()
        all_probs.append(probs)
        all_masks.append(masks.numpy())
    return np.concatenate(all_probs, axis=0), np.concatenate(all_masks, axis=0)


def evaluate_predictions(
    probs: np.ndarray,
    masks: np.ndarray,
    thr: float = 0.5,
    min_area: int = 0,
    fp_min_fraction: float = 0.001,
) -> tuple[float, float, float]:
    """Compute mean positive Dice, mean positive IoU, and negative-image FP rate."""
    dices, ious, fps = [], [], []
    for prob_map, gt_map in zip(probs, masks):
        pred = (prob_map[0] >= thr).astype(np.uint8)
        pred = filter_small_components(pred, min_area)
        gt = (gt_map[0] > 0.5).astype(np.uint8)

        if gt.sum() > 0:
            inter = np.logical_and(pred, gt).sum()
            union = np.logical_or(pred, gt).sum()
            dices.append((2.0 * inter) / (pred.sum() + gt.sum() + 1e-8))
            ious.append(inter / (union + 1e-8))
        else:
            fps.append(float((pred.sum() / pred.size) >= fp_min_fraction))

    mean_dice = float(np.mean(dices)) if dices else float("nan")
    mean_iou = float(np.mean(ious)) if ious else float("nan")
    mean_fp = float(np.mean(fps)) if fps else float("nan")
    return mean_dice, mean_iou, mean_fp


def grid_search_postprocessing(
    val_probs: np.ndarray,
    val_masks: np.ndarray,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    min_areas: tuple[int, ...] = DEFAULT_MIN_AREAS,
    fp_min_fraction: float = 0.001,
) -> tuple[float, int, float]:
    """Select ``(threshold, min_area)`` maximizing validation positive Dice."""
    best_dice = -1.0
    best_thr, best_area = 0.5, 0

    for thr in thresholds:
        for min_area in min_areas:
            dice, _, _ = evaluate_predictions(
                val_probs,
                val_masks,
                thr=thr,
                min_area=min_area,
                fp_min_fraction=fp_min_fraction,
            )
            if dice > best_dice:
                best_dice = dice
                best_thr = float(thr)
                best_area = int(min_area)

    return best_thr, best_area, best_dice
