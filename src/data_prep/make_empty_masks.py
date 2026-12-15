"""Generate all-zero binary PNG masks for negative images (is_positive_globules == 0).

Each output mask preserves the exact width and height of its corresponding source image.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils import find_image_path

DEFAULT_DATASET_DIR = Path("data/raw/student_dermoscopy_segmentation_dataset_v1")
DEFAULT_SPLITS_DIR = Path("data/splits")
DEFAULT_MASKS_DIR = Path("data/masks")
SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--masks-dir", type=Path, default=DEFAULT_MASKS_DIR)
    return parser.parse_args()


def save_empty_mask(image_path: Path, output_mask_path: Path) -> None:
    """Save an all-zero grayscale ('L') PNG matching ``image_path`` dimensions."""
    with Image.open(image_path) as img:
        width, height = img.size

    empty_mask = np.zeros((height, width), dtype=np.uint8)
    output_mask_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(empty_mask, mode="L").save(output_mask_path)


def generate_masks_for_split(
    split_name: str,
    splits_dir: Path,
    masks_dir: Path,
    dataset_dir: Path,
) -> int:
    """Create empty masks for all negative rows in a split CSV."""
    split_csv = splits_dir / f"{split_name}.csv"
    if not split_csv.is_file():
        raise FileNotFoundError(f"Split CSV not found: {split_csv}")

    df = pd.read_csv(split_csv)
    if "is_positive_globules" not in df.columns:
        raise ValueError(f"Missing 'is_positive_globules' column in {split_csv}")

    neg_df = df[df["is_positive_globules"] == 0]
    count = 0
    for _, row in neg_df.iterrows():
        image_id = str(row["image_id"]).strip()
        img_path = find_image_path(row, dataset_dir)
        mask_path = masks_dir / split_name / f"{image_id}.png"
        save_empty_mask(img_path, mask_path)
        count += 1

    print(f"[{split_name:5s}] {count:3d} empty masks saved to {masks_dir / split_name}")
    return count


def main() -> None:
    args = parse_args()
    total = sum(
        generate_masks_for_split(split_name, args.splits_dir, args.masks_dir, args.dataset_dir)
        for split_name in SPLITS
    )
    print(f"[OK] Total empty masks generated: {total}")


if __name__ == "__main__":
    main()
