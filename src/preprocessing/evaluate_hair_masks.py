from pathlib import Path
import csv
import numpy as np
from PIL import Image


GT_DIR = Path("data/hair_eval/SegmentationClass")
PRED_DIR = Path("data/hair_eval/predicted/masks")
OUTPUT_DIR = Path("data/hair_eval/metrics")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_mask(path):
    image = np.array(Image.open(path))

    if image.ndim == 2:
        return image > 0

    return np.any(image[:, :, :3] > 0, axis=2)


def divide(a, b):
    return a / b if b != 0 else 0.0


tp_total = 0
fp_total = 0
fn_total = 0
results = []

gt_files = sorted(GT_DIR.glob("*.png"))

if not gt_files:
    raise FileNotFoundError(
        f"Nessuna maschera trovata in {GT_DIR}"
    )

for gt_path in gt_files:
    pred_path = PRED_DIR / gt_path.name

    if not pred_path.exists():
        print(f"Predizione mancante: {gt_path.name}")
        continue

    gt = read_mask(gt_path)
    pred = read_mask(pred_path)

    if gt.shape != pred.shape:
        print(
            f"Dimensioni diverse per {gt_path.name}: "
            f"GT={gt.shape}, prediction={pred.shape}"
        )
        continue

    tp = int(np.logical_and(gt, pred).sum())
    fp = int(np.logical_and(~gt, pred).sum())
    fn = int(np.logical_and(gt, ~pred).sum())

    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    iou = divide(tp, tp + fp + fn)
    dice = divide(2 * tp, 2 * tp + fp + fn)

    tp_total += tp
    fp_total += fp
    fn_total += fn

    results.append({
        "image": gt_path.name,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "iou": iou,
        "dice": dice,
    })

    print(
        f"{gt_path.name}: "
        f"Precision={precision:.4f} | "
        f"Recall={recall:.4f} | "
        f"IoU={iou:.4f} | "
        f"Dice={dice:.4f}"
    )


precision_total = divide(tp_total, tp_total + fp_total)
recall_total = divide(tp_total, tp_total + fn_total)
iou_total = divide(tp_total, tp_total + fp_total + fn_total)
dice_total = divide(
    2 * tp_total,
    2 * tp_total + fp_total + fn_total
)


summary_path = OUTPUT_DIR / "metrics_summary.csv"

with summary_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "TP",
        "FP",
        "FN",
        "precision",
        "recall",
        "iou",
        "dice",
        "evaluated_images",
    ])
    writer.writerow([
        tp_total,
        fp_total,
        fn_total,
        precision_total,
        recall_total,
        iou_total,
        dice_total,
        len(results),
    ])


per_image_path = OUTPUT_DIR / "metrics_per_image.csv"

with per_image_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "image",
            "TP",
            "FP",
            "FN",
            "precision",
            "recall",
            "iou",
            "dice",
        ],
    )
    writer.writeheader()
    writer.writerows(results)


print("\n===== AGGREGATED RESULTS =====")
print(f"Evaluated images: {len(results)}")
print(f"TP: {tp_total}")
print(f"FP: {fp_total}")
print(f"FN: {fn_total}")
print(f"Precision: {precision_total:.4f}")
print(f"Recall: {recall_total:.4f}")
print(f"IoU: {iou_total:.4f}")
print(f"Dice: {dice_total:.4f}")
print(f"\nResults saved to: {OUTPUT_DIR}")