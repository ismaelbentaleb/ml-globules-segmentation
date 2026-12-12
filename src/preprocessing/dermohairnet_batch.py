"""Automatic hair-mask prediction and inpainting with DermoHairNet.

The bundled DermoHairNet checkpoint was trained on grayscale 512x512 inputs.
This script reproduces that preprocessing, loads the model once, restores
each predicted mask to the original image size, optionally dilates it, and
inpaints only the image. Globule masks are never read or changed.

Run on the 20 pilot images:
    python src/preprocessing/dermohairnet_batch.py \
        --input-dir ../student_dermoscopy_segmentation_dataset_v1/images \
        --ids-csv src/data_prep/data/splits/pilot_from_train.csv \
        --model .tools/DermoHairNet-main/unet_512.h5 \
        --output-dir data/hair_auto/pilot
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import cv2
import numpy as np
from keras.utils import normalize


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MODEL_SIZE = 512


def load_ids(ids_csv: Path | None) -> set[str] | None:
    """Load image IDs from pilot_from_train.csv or return None for all images."""
    if ids_csv is None:
        return None

    with ids_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "image_id" not in reader.fieldnames:
            raise ValueError(f"CSV must contain an image_id column: {ids_csv}")
        return {row["image_id"].strip() for row in reader if row.get("image_id")}


def find_images(input_dir: Path, ids: set[str] | None) -> list[Path]:
    paths = sorted(
        path for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if ids is None:
        return paths
    return [path for path in paths if path.stem in ids]


def predict_mask(model, image_bgr: np.ndarray, dilation: int) -> np.ndarray:
    """Predict a binary full-resolution hair mask using DermoHairNet."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray_512 = cv2.resize(gray, (MODEL_SIZE, MODEL_SIZE), interpolation=cv2.INTER_AREA)
    model_input = np.expand_dims(gray_512, axis=(0, 3))
    model_input = normalize(model_input, axis=1)

    prediction = model.predict(model_input, verbose=0)
    mask_512 = np.argmax(prediction, axis=3)[0].astype(np.uint8)
    mask = cv2.resize(
        mask_512,
        (image_bgr.shape[1], image_bgr.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    mask = np.where(mask > 0, 255, 0).astype(np.uint8)

    if dilation > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.dilate(mask, kernel, iterations=dilation)
    return mask


def save_overlay(image_bgr: np.ndarray, mask: np.ndarray, path: Path) -> None:
    overlay = image_bgr.copy()
    overlay[mask > 0] = (0, 0, 255)
    result = cv2.addWeighted(image_bgr, 0.65, overlay, 0.35, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), result)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--architecture",
        type=Path,
        required=True,
        help="DermoHairNet segmentation.py used to rebuild the legacy H5 architecture.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--ids-csv",
        type=Path,
        default=None,
        help="Optional CSV with image_id column; omit to process every image.",
    )
    parser.add_argument("--dilation", type=int, default=0)
    parser.add_argument("--inpaint-radius", type=int, default=3)
    return parser.parse_args()


def load_legacy_model(model_path: Path, architecture_path: Path):
    """Rebuild the original U-Net and load weights from the legacy H5 file."""
    if not architecture_path.is_file():
        raise SystemExit(f"Architecture file not found: {architecture_path}")

    spec = importlib.util.spec_from_file_location("dermohairnet_segmentation", architecture_path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot load architecture module: {architecture_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    model = module.multi_unet_model(2, MODEL_SIZE, MODEL_SIZE, 1)
    model.load_weights(model_path)
    return model


def main() -> None:
    args = parse_args()
    if not args.input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {args.input_dir}")
    if not args.model.is_file():
        raise SystemExit(f"Model not found: {args.model}")

    ids = load_ids(args.ids_csv)
    image_paths = find_images(args.input_dir, ids)
    if not image_paths:
        raise SystemExit("No matching images found.")

    print(f"Loading model weights: {args.model}")
    model = load_legacy_model(args.model, args.architecture)
    masks_dir = args.output_dir / "masks"
    hairless_dir = args.output_dir / "hairless"
    overlays_dir = args.output_dir / "overlays"
    manifest_path = args.output_dir / "manifest.csv"
    for directory in (masks_dir, hairless_dir, overlays_dir):
        directory.mkdir(parents=True, exist_ok=True)

    valid_paths = []
    images = []
    model_inputs = []
    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[WARN] Cannot read {image_path}")
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_512 = cv2.resize(gray, (MODEL_SIZE, MODEL_SIZE), interpolation=cv2.INTER_AREA)
        model_input = np.expand_dims(gray_512, axis=(0, 3))
        model_inputs.append(normalize(model_input, axis=1))
        valid_paths.append(image_path)
        images.append(image)

    if not model_inputs:
        raise SystemExit("No readable images found.")

    print(f"Predicting {len(model_inputs)} images in batches...")
    batch = np.concatenate(model_inputs, axis=0)
    predictions = model.predict(batch, batch_size=4, verbose=1)

    rows = []
    for index, (image_path, image, prediction) in enumerate(
        zip(valid_paths, images, predictions), start=1
    ):
        mask_512 = np.argmax(prediction, axis=2).astype(np.uint8)
        mask = cv2.resize(
            mask_512,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        mask = np.where(mask > 0, 255, 0).astype(np.uint8)
        if args.dilation > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask = cv2.dilate(mask, kernel, iterations=args.dilation)

        hairless = cv2.inpaint(image, mask, float(args.inpaint_radius), cv2.INPAINT_TELEA)
        stem = image_path.stem

        mask_path = masks_dir / f"{stem}.png"
        hairless_path = hairless_dir / image_path.name
        overlay_path = overlays_dir / image_path.name
        cv2.imwrite(str(mask_path), mask)
        cv2.imwrite(str(hairless_path), hairless)
        save_overlay(image, mask, overlay_path)

        rows.append(
            {
                "image_id": stem,
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "hairless_path": str(hairless_path),
                "hair_pixels": int(np.count_nonzero(mask)),
                "hair_fraction": float(np.count_nonzero(mask) / mask.size),
            }
        )
        print(f"[{index:02d}/{len(image_paths):02d}] {image_path.name}")

    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone. Results saved to: {args.output_dir}")
    print(f"Processed images: {len(rows)}")


if __name__ == "__main__":
    main()
