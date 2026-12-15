"""Evaluate predicted binary hair masks against manual ground-truth hair masks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_GT_DIR = Path("data/hair_eval/SegmentationClass")
DEFAULT_PRED_DIR = Path("data/hair_eval/predicted/masks")
DEFAULT_OUTPUT_DIR = Path("data/hair_eval/metrics")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-dir", type=Path, default=DEFAULT_GT_DIR)
    parser.add_argument("--pred-dir", type=Path, default=DEFAULT_PRED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def read_mask(path: Path) -> np.ndarray:
    """Load a PNG mask as a boolean 2D array."""
    image = np.array(Image.open(path))
    if image.ndim == 2:
        return image > 0
    return np.any(image[:, :, :3] > 0, axis=2)


def safe_divide(numerator: float, denominator: float) -> float:
    """Return ``numerator / denominator`` or ``0.0`` when denominator is zero."""
    return numerator / denominator if denominator != 0 else 0.0


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    gt_files = sorted(args.gt_dir.glob("*.png"))
    if not gt_files:
        raise FileNotFoundError(f"No ground-truth masks found in {args.gt_dir}")

    tp_total = fp_total = fn_total = 0
    results = []

    for gt_path in gt_files:
        pred_path = args.pred_dir / gt_path.name
        if not pred_path.exists():
            print(f"[WARN] Missing prediction: {gt_path.name}")
            continue

        gt = read_mask(gt_path)
        pred = read_mask(pred_path)
        if gt.shape != pred.shape:
            print(f"[WARN] Shape mismatch for {gt_path.name}: GT={gt.shape}, pred={pred.shape}")
            continue

        tp = int(np.logical_and(gt, pred).sum())
        fp = int(np.logical_and(~gt, pred).sum())
        fn = int(np.logical_and(gt, ~pred).sum())

        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        iou = safe_divide(tp, tp + fp + fn)
        dice = safe_divide(2 * tp, 2 * tp + fp + fn)

        tp_total += tp
        fp_total += fp
        fn_total += fn

        results.append(
            {
                "image": gt_path.name,
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "precision": precision,
                "recall": recall,
                "iou": iou,
                "dice": dice,
            }
        )
        print(
            f"{gt_path.name}: Precision={precision:.4f} | Recall={recall:.4f} | "
            f"IoU={iou:.4f} | Dice={dice:.4f}"
        )

    precision_total = safe_divide(tp_total, tp_total + fp_total)
    recall_total = safe_divide(tp_total, tp_total + fn_total)
    iou_total = safe_divide(tp_total, tp_total + fp_total + fn_total)
    dice_total = safe_divide(2 * tp_total, 2 * tp_total + fp_total + fn_total)

    summary_path = args.output_dir / "metrics_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["TP", "FP", "FN", "precision", "recall", "iou", "dice", "evaluated_images"])
        writer.writerow(
            [tp_total, fp_total, fn_total, precision_total, recall_total, iou_total, dice_total, len(results)]
        )

    per_image_path = args.output_dir / "metrics_per_image.csv"
    fieldnames = ["image", "TP", "FP", "FN", "precision", "recall", "iou", "dice"]
    with per_image_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\n===== AGGREGATED RESULTS =====")
    print(f"Evaluated images: {len(results)}")
    print(f"TP={tp_total} | FP={fp_total} | FN={fn_total}")
    print(f"Precision={precision_total:.4f} | Recall={recall_total:.4f} | IoU={iou_total:.4f} | Dice={dice_total:.4f}")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
