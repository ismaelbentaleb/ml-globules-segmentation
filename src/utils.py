"""Shared filesystem and reproducibility helpers across data prep and modeling."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def find_image_path(row: pd.Series, dataset_dir: Path) -> Path:
    """Resolve the image file path for a split-CSV row inside ``dataset_dir``."""
    path_cols = ("image_path", "filepath", "file_path", "rel_path", "path", "img_path")

    for col in path_cols:
        if col in row and pd.notna(row[col]):
            raw_str = str(row[col]).strip()
            for candidate in (Path(raw_str), dataset_dir / raw_str, dataset_dir / "images" / raw_str):
                if candidate.is_file():
                    return candidate

    image_id = str(row["image_id"]).strip()
    images_dir = dataset_dir / "images"

    for ext in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{image_id}{ext}"
        if candidate.is_file():
            return candidate

    matches = list(images_dir.glob(f"{image_id}.*"))
    if matches:
        return matches[0]

    raise FileNotFoundError(f"Image not found for image_id='{image_id}' in {images_dir}")


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch (if installed) for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
