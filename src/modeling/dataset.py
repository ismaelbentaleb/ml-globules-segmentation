"""Dataset, letterbox resizing, luminance-only CLAHE, and Albumentations transforms."""

from __future__ import annotations

from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.utils import find_image_path

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def apply_clahe_rgb(
    img_np: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE strictly to the CIELAB L* channel while preserving a* and b*."""
    lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_chan)
    return cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2RGB)


def letterbox(image: Image.Image, mask: Image.Image, size: int) -> tuple[Image.Image, Image.Image]:
    """Isotropically scale ``image`` and ``mask`` to ``size`` and zero-pad to a square."""
    w, h = image.size
    scale = size / max(w, h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))

    image_resized = image.resize((new_w, new_h), Image.BILINEAR)
    mask_resized = mask.resize((new_w, new_h), Image.NEAREST)

    offset = ((size - new_w) // 2, (size - new_h) // 2)
    canvas_img = Image.new("RGB", (size, size), (0, 0, 0))
    canvas_mask = Image.new("L", (size, size), 0)
    canvas_img.paste(image_resized, offset)
    canvas_mask.paste(mask_resized, offset)
    return canvas_img, canvas_mask


def build_train_transforms() -> A.Compose:
    """Synchronized geometric + image-only photometric augmentations for training."""
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                scale=(0.85, 1.15),
                translate_percent=(-0.06, 0.06),
                rotate=(-45, 45),
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
                border_mode=cv2.BORDER_CONSTANT,
                p=0.7,
            ),
            A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03, p=0.5),
        ]
    )


class GlobuleDataset(Dataset):
    """Cached RGB + binary mask dataset returning ``(image, mask, is_positive, image_id)``."""

    def __init__(
        self,
        df: pd.DataFrame,
        split: str,
        dataset_dir: Path,
        masks_dir: Path,
        img_size: int,
        train: bool = False,
        use_clahe: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.split = split
        self.train = train
        self.img_size = img_size
        self.transform = build_train_transforms() if train else None
        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)

        self.images: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []
        self.ids: list[str] = []
        self.labels: list[int] = []

        for _, row in self.df.iterrows():
            image_id = str(row["image_id"]).strip()
            img = Image.open(find_image_path(row, dataset_dir)).convert("RGB")
            mask_path = masks_dir / split / f"{image_id}.png"
            mask = Image.open(mask_path).convert("L")
            mask = mask.point(lambda v: 255 if v > 0 else 0)

            img, mask = letterbox(img, mask, img_size)
            img_np = np.array(img, dtype=np.uint8)
            if use_clahe:
                img_np = apply_clahe_rgb(img_np)

            self.images.append(img_np)
            self.masks.append((np.array(mask) > 0).astype(np.uint8))
            self.ids.append(image_id)
            self.labels.append(int(row["is_positive_globules"]))

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int, str]:
        img, mask = self.images[idx], self.masks[idx]
        if self.transform is not None:
            augmented = self.transform(image=img, mask=mask)
            img, mask = augmented["image"], augmented["mask"]

        img_norm = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        img_tensor = torch.from_numpy(img_norm.transpose(2, 0, 1).copy())
        mask_tensor = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
        return img_tensor, mask_tensor, self.labels[idx], self.ids[idx]
