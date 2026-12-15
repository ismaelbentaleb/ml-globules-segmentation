"""Copy positive globule images (is_positive_globules == 1) per split for CVAT annotation."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils import find_image_path

DEFAULT_DATASET_DIR = Path("data/raw/student_dermoscopy_segmentation_dataset_v1")
DEFAULT_SPLITS_DIR = Path("data/splits")
DEFAULT_OUT_DIR = Path("data/positive_images")
SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def extract_positives_for_split(
    split_name: str,
    splits_dir: Path,
    dataset_dir: Path,
    out_dir: Path,
) -> int:
    """Copy positive images from ``split_name`` into ``out_dir / split_name``."""
    split_csv = splits_dir / f"{split_name}.csv"
    if not split_csv.is_file():
        raise FileNotFoundError(f"Split CSV not found: {split_csv}")

    df = pd.read_csv(split_csv)
    pos_df = df[df["is_positive_globules"] == 1]

    split_out_dir = out_dir / split_name
    split_out_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for _, row in pos_df.iterrows():
        src_path = find_image_path(row, dataset_dir)
        shutil.copy2(src_path, split_out_dir / src_path.name)
        copied += 1

    print(f"[{split_name:5s}] {copied:3d} positive images copied -> {split_out_dir}")
    return copied


def main() -> None:
    args = parse_args()
    total = sum(
        extract_positives_for_split(split_name, args.splits_dir, args.dataset_dir, args.out_dir)
        for split_name in SPLITS
    )
    print(f"[OK] Total positive images extracted: {total}")


if __name__ == "__main__":
    main()
