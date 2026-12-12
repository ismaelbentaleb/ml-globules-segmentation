"""Unify Tony's globule masks with the group's "region" annotation style.

Tony annotated globule by globule (many tiny polygons); Isma and Alice annotated regions
(a few bigger polygons). This script merges Tony's nearby dots into regions with a
morphological closing (dilate, then erode) whose size is a fraction of the image size.

It never touches the original masks. It writes a COMPLETE copy of the masks folder to --out-dir:
- masks of images that appear in Tony's CVAT XML  -> merged into regions
- every other mask (Isma, Alice, negatives)        -> copied unchanged

Usage (from src/data_prep, same folder as cvat_to_masks.py):
    python unify_tony_masks.py --annotations-xml ..\\..\\anotations\\annotations_tony.xml ^
        --masks-dir data\\masks --out-dir data\\masks_unified
"""
import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

CLOSE_FRACTION = 0.06  # closing kernel = 6% of the longest image side (tuned to match Isma/Alice)


def image_ids_in_xml(xml_path):
    """Return the image ids (file name without extension) annotated in a CVAT XML."""
    ids = set()
    for im in ET.parse(xml_path).getroot().iter("image"):
        ids.add(Path(im.get("name")).stem)
    return ids


def unify(mask, fraction):
    """Merge nearby blobs of a 0/255 mask into regions with a morphological closing."""
    k = max(3, int(round(fraction * max(mask.shape))))
    k += 1 - k % 2  # kernel size must be odd
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations-xml", type=Path, required=True, help="Tony's CVAT XML")
    ap.add_argument("--masks-dir", type=Path, required=True, help="original masks (data/masks)")
    ap.add_argument("--out-dir", type=Path, required=True, help="new folder for the unified masks")
    ap.add_argument("--fraction", type=float, default=CLOSE_FRACTION)
    args = ap.parse_args()

    if args.out_dir.resolve() == args.masks_dir.resolve():
        raise SystemExit("--out-dir must be a different folder from --masks-dir (originals are never overwritten).")

    tony_ids = image_ids_in_xml(args.annotations_xml)
    n_changed = n_copied = 0
    for src in sorted(args.masks_dir.rglob("*.png")):
        dst = args.out_dir / src.relative_to(args.masks_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.stem in tony_ids:
            mask = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
            before = (mask > 0).mean()
            out = unify(mask, args.fraction)
            cv2.imwrite(str(dst), out)
            n_changed += 1
            print(f"unified {src.parent.name}/{src.name}: area {before * 100:.2f}% -> {(out > 0).mean() * 100:.2f}%")
        else:
            shutil.copy2(src, dst)
            n_copied += 1
    print(f"\nDone. Unified: {n_changed} masks (Tony's). Copied unchanged: {n_copied}. Output: {args.out_dir}")


if __name__ == "__main__":
    main()
