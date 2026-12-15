"""Shared code for the globule segmentation notebooks.

Keep this file next to the notebook (locally) or in MyDrive/ML_Project (Colab), so that every
experiment uses exactly the same data pipeline and the same metrics.

Contents
- find_image_path / mask_path_for : locate the files of one split row
- letterbox                        : resize keeping the aspect ratio + black padding
- augment                          : random flips, rotations, brightness/contrast (training only)
- GlobuleDataset                   : cached Dataset returning (image, mask, is_positive, image_id)
- evaluate                         : loss + Dice / IoU on positives + false-positive rate on negatives
"""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)  # the pretrained encoder expects this normalization
IMAGENET_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------
def find_image_path(row, dataset_dir):
    """Return the path of the image of a split row (CSV path column if present, else images/<image_id>.*)."""
    for col in ["image_path", "filepath", "file_path", "rel_path", "path", "img_path"]:
        if col in row and row[col] == row[col] and str(row[col]).strip():  # not NaN, not empty
            raw = str(row[col]).strip()
            for candidate in [Path(raw), dataset_dir / raw, dataset_dir / "images" / raw]:
                if candidate.is_file():
                    return candidate
    image_id = str(row["image_id"]).strip()
    matches = list((dataset_dir / "images").glob(f"{image_id}.*"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Image not found for image_id='{image_id}' (looked in {dataset_dir})")


def mask_path_for(split, image_id, masks_dir):
    return masks_dir / split / f"{image_id}.png"


# ----------------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------------
def letterbox(image, mask, size):
    """Resize so the longest side equals `size`, keep the aspect ratio, pad with zeros to a square."""
    w, h = image.size
    scale = size / max(w, h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))

    image = image.resize((new_w, new_h), Image.BILINEAR)   # smooth filter for the image
    mask = mask.resize((new_w, new_h), Image.NEAREST)      # NEAREST keeps the mask strictly 0/1

    offset = ((size - new_w) // 2, (size - new_h) // 2)
    canvas_img = Image.new("RGB", (size, size), (0, 0, 0))
    canvas_mask = Image.new("L", (size, size), 0)
    canvas_img.paste(image, offset)
    canvas_mask.paste(mask, offset)
    return canvas_img, canvas_mask


def augment(img, mask):
    """Same geometric change for image and mask; brightness/contrast on the image only."""
    if random.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    if random.random() < 0.5:
        img, mask = img[::-1, :], mask[::-1, :]
    k = random.randint(0, 3)
    if k:
        img, mask = np.rot90(img, k), np.rot90(mask, k)
    if random.random() < 0.5:
        alpha = random.uniform(0.85, 1.15)
        beta = random.uniform(-15, 15)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
class GlobuleDataset(Dataset):
    """Returns (image, mask, is_positive, image_id). Everything is loaded and resized once, then cached in RAM."""

    def __init__(self, df, split, dataset_dir, masks_dir, img_size, train=False):
        self.df = df.reset_index(drop=True)
        self.split = split
        self.train = train
        self.img_size = img_size
        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)

        self.images, self.masks, self.ids, self.labels = [], [], [], []
        for _, row in self.df.iterrows():
            image_id = str(row["image_id"]).strip()
            img = Image.open(find_image_path(row, dataset_dir)).convert("RGB")
            mask = Image.open(mask_path_for(split, image_id, masks_dir)).convert("L")
            mask = mask.point(lambda v: 255 if v > 0 else 0)      # any non-zero pixel is a globule

            img, mask = letterbox(img, mask, img_size)
            self.images.append(np.array(img, dtype=np.uint8))
            self.masks.append((np.array(mask) > 0).astype(np.uint8))   # 0/1
            self.ids.append(image_id)
            self.labels.append(int(row["is_positive_globules"]))

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img, mask = self.images[idx], self.masks[idx]
        if self.train:
            img, mask = augment(img, mask)
        img = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        img = torch.from_numpy(img.transpose(2, 0, 1).copy())                 # (3, H, W)
        mask = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)         # (1, H, W)
        return img, mask, self.labels[idx], self.ids[idx]


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, criterion, device, threshold=0.5, fp_min_fraction=0.001):
    """Run the model on a loader (no training) and return loss + metrics.

    Dice / IoU are averaged over the positive images. The false-positive rate is the share of NEGATIVE
    images where the model paints at least `fp_min_fraction` of the image.
    """
    model.eval()
    total_loss, n_images = 0.0, 0
    dice_pos, iou_pos, neg_fracs = [], [], []

    for imgs, masks, labels, ids in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        logits = model(imgs)
        total_loss += criterion(logits, masks).item() * len(ids)
        n_images += len(ids)

        preds = (torch.sigmoid(logits) > threshold).float()
        inter = (preds * masks).sum(dim=(1, 2, 3))
        pred_area = preds.sum(dim=(1, 2, 3))
        true_area = masks.sum(dim=(1, 2, 3))
        union = pred_area + true_area - inter

        for i in range(len(ids)):
            if true_area[i] > 0:                     # a positive image with a real mask
                dice_pos.append((2 * inter[i] / (pred_area[i] + true_area[i])).item())
                iou_pos.append((inter[i] / union[i]).item())
            elif labels[i] == 0:                     # a negative image: how much did we paint?
                neg_fracs.append((pred_area[i] / masks[i].numel()).item())

    neg_fracs = np.array(neg_fracs)
    return {
        "loss": total_loss / n_images,
        "dice_pos": float(np.mean(dice_pos)) if dice_pos else float("nan"),
        "iou_pos": float(np.mean(iou_pos)) if iou_pos else float("nan"),
        "fp_rate_neg": float((neg_fracs >= fp_min_fraction).mean()) if len(neg_fracs) else float("nan"),
        "n_pos": len(dice_pos),
        "n_neg": len(neg_fracs),
    }
