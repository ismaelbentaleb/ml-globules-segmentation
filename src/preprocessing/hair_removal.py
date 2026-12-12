"""Baseline hair detection and inpainting for dermoscopic images.

This is a classical DullRazor-style baseline, not the final SegFormer model.
It detects dark hair-like structures with a morphological black-hat filter,
saves the binary hair mask, and inpaints only the image. Globule masks are
never modified by this script.

Example:
    python src/preprocessing/hair_removal.py \
        --input-dir data/images \
        --output-dir data/processed_hairless \
        --hair-mask-dir data/hair_masks \
        --preview-dir data/hair_previews \
        --csv data/hair_annotations.csv

The optional CSV must contain an ``image_name`` column. If it contains a
``hair_interferes`` column, only rows with value 1 are processed; the other
images are copied unchanged to the output directory.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = s{".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def odd_kernel_size(value: int) -> int:
    """Return a positive odd kernel size suitable for OpenCV."""
    value = max(3, int(value))
    return value if value % 2 else value + 1


def detect_hair_mask(
    image: np.ndarray,
    blackhat_kernel: int | None = None,
    dilation: int = 1,
) -> np.ndarray:
    """Detect dark, thin hair-like structures and return a binary mask."""
    height, width = image.shape[:2]
    if blackhat_kernel is None:
        blackhat_kernel = odd_kernel_size(round(min(height, width) / 40))
    else:
        blackhat_kernel = odd_kernel_size(blackhat_kernel)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (blackhat_kernel, blackhat_kernel)
    )
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    # Otsu makes the first baseline usable across different image exposures.
    _, mask = cv2.threshold(
        blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Remove isolated single-pixel noise, then conservatively include nearby
    # shadow pixels. The dilation is intentionally small because globules are
    # the downstream target and must not be erased from the image.
    clean_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, clean_kernel)
    if dilation > 0:
        mask = cv2.dilate(mask, clean_kernel, iterations=dilation)

    return mask


def inpaint_image(image: np.ndarray, hair_mask: np.ndarray, radius: int) -> np.ndarray:
    """Fill detected hair pixels without changing any globule mask."""
    return cv2.inpaint(image, hair_mask, float(radius), cv2.INPAINT_TELEA)


def read_csv_selection(csv_path: Path | None) -> dict[str, bool]:
    """Return image_name -> hair_interferes selection from the optional CSV."""
    if csv_path is None:
        return {}

    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    if not rows or "image_name" not in rows[0]:
        raise ValueError("The CSV must contain an 'image_name' column.")

    selection = {}
    for row in rows:
        image_name = Path(row["image_name"].strip()).name
        value = row.get("hair_interferes", "1").strip().lower()
        selection[image_name] = value in {"1", "true", "yes", "y"}
    return selection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hair-mask-dir", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path, default=None)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--blackhat-kernel", type=int, default=None)
    parser.add_argument("--dilation", type=int, default=1)
    parser.add_argument("--inpaint-radius", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {args.input_dir}")

    selection = read_csv_selection(args.csv)
    image_paths = sorted(
        path for path in args.input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise SystemExit(f"No images found in {args.input_dir}")

    processed = 0
    copied = 0
    failed = 0

    for image_path in image_paths:
        relative = image_path.relative_to(args.input_dir)
        output_path = args.output_dir / relative
        mask_path = args.hair_mask_dir / relative.with_suffix(".png")

        if not args.overwrite and (output_path.exists() or mask_path.exists()):
            print(f"[SKIP] output already exists: {relative}")
            continue

        output_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)

        # Images not marked as interfering are preserved exactly and receive
        # an empty hair mask, which keeps the dataset bookkeeping simple.
        if selection and not selection.get(image_path.name, False):
            shutil.copy2(image_path, output_path)
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                print(f"[ERROR] cannot read {image_path}")
                failed += 1
                continue
            empty = np.zeros(image.shape[:2], dtype=np.uint8)
            cv2.imwrite(str(mask_path), empty)
            copied += 1
            continue

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[ERROR] cannot read {image_path}")
            failed += 1
            continue

        hair_mask = detect_hair_mask(
            image,
            blackhat_kernel=args.blackhat_kernel,
            dilation=args.dilation,
        )
        hairless = inpaint_image(image, hair_mask, args.inpaint_radius)

        cv2.imwrite(str(output_path), hairless)
        cv2.imwrite(str(mask_path), hair_mask)

        if args.preview_dir is not None:
            preview = image.copy()
            preview[hair_mask > 0] = (0, 0, 255)
            preview_path = args.preview_dir / relative
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(preview_path), preview)

        processed += 1

    print("\n=== Hair-removal baseline summary ===")
    print(f"Detected and inpainted: {processed}")
    print(f"Copied unchanged:       {copied}")
    print(f"Failed:                 {failed}")


if __name__ == "__main__":
    main()
