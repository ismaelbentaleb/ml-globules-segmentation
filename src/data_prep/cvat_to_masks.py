"""
cvat_to_masks.py

Convert the globule polygons annotated in CVAT into binary PNG masks.

What it does
------------
1. Reads every CVAT XML export ("CVAT for images 1.1") found in --annotations-dir
   (several XML files, e.g. one per annotator, are fine).
2. For each annotated image, draws its globule polygons on an all-zero canvas
   of the original image size (globule pixels = 255, background = 0).
3. Saves the mask as <masks-dir>/<split>/<image_id>.png. The split (train/val/test)
   comes from the CSV files in --splits-dir, so the masks always end up in the
   split the image was originally assigned to.
4. Runs consistency checks and prints a summary.

Negative images (is_positive_globules == 0) are NOT handled here: their empty
masks are created by the separate script that already exists.

Run it from the repo root, for example:
    python src/data_prep/cvat_to_masks.py \
        --annotations-dir annotations \
        --splits-dir data/splits \
        --masks-dir data/masks \
        --manifest data/raw/student_dermoscopy_segmentation_dataset_v1/metadata/student_manifest.csv

Assumptions
-----------
- XML export format: "CVAT for images 1.1", with polygon shapes labelled "globules"
  (see LABEL_NAMES). Polygons with any other label are reported, not drawn.
- Each split CSV has the columns `image_id` and `is_positive_globules`.
- The images uploaded to CVAT were the original ones (not resized), so polygon
  coordinates are in original-image pixels.
"""

import argparse
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

LABEL_NAMES = {"globules"}  # accepted CVAT label name (case-insensitive)
MASK_VALUE = 255                       # pixel value of globules in the saved PNG (0 = background)
SPLITS = ["train", "val", "test"]


def parse_args() -> argparse.Namespace:
    """Paths come from the command line so every teammate can use their own."""
    parser = argparse.ArgumentParser(description="CVAT polygons -> binary masks")
    parser.add_argument("--annotations-dir", type=Path, required=True,
                        help="Folder with the CVAT XML exports (searched recursively)")
    parser.add_argument("--splits-dir", type=Path, required=True,
                        help="Folder with train.csv, val.csv and test.csv")
    parser.add_argument("--masks-dir", type=Path, required=True,
                        help="Output folder; masks go to <masks-dir>/<split>/<image_id>.png")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="Optional student_manifest.csv, used to check image sizes")
    return parser.parse_args()


def parse_points(points_str: str) -> list:
    """Turn CVAT's 'x1,y1;x2,y2;...' string into [(x1, y1), (x2, y2), ...]."""
    return [tuple(float(v) for v in pair.split(",")) for pair in points_str.split(";")]


def load_split_map(splits_dir: Path) -> dict:
    """Return {image_id: (split_name, is_positive)} read from the train/val/test CSVs."""
    split_map = {}
    for split in SPLITS:
        csv_path = splits_dir / f"{split}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Split file not found: {csv_path}")
        df = pd.read_csv(csv_path)
        for row in df.itertuples():
            image_id = str(row.image_id).strip()
            if image_id in split_map:
                print(f"[WARN] {image_id} appears in more than one split CSV")
            split_map[image_id] = (split, int(row.is_positive_globules))
    return split_map


def read_cvat_xml(xml_path: Path):
    """
    Yield one tuple per <image> in a CVAT XML:
        (image_id, width, height, polygons, unsupported_shapes)
    - polygons: list of point lists, only for the globule label(s) in LABEL_NAMES
    - unsupported_shapes: Counter of everything else (ellipse, box, polygons with
      another label, ...), which is NOT converted; the caller warns about it so
      nothing is lost silently.
    """
    root = ET.parse(xml_path).getroot()
    for image_node in root.iter("image"):
        image_id = Path(image_node.get("name")).stem  # "DERM_402639.jpg" -> "DERM_402639"
        width = int(image_node.get("width"))
        height = int(image_node.get("height"))

        polygons = []
        unsupported = Counter()
        for shape in image_node:  # direct children: polygon, ellipse, box, ...
            if shape.tag == "polygon":
                label = (shape.get("label") or "").strip().lower()
                if label in LABEL_NAMES:
                    polygons.append(parse_points(shape.get("points")))
                else:
                    unsupported[f"polygon[{label}]"] += 1  # polygon with an unexpected label
            else:
                unsupported[shape.tag] += 1

        yield image_id, width, height, polygons, unsupported


def polygons_to_mask(polygons: list, width: int, height: int) -> Image.Image:
    """Draw all polygons on an all-zero canvas of size (width, height)."""
    mask = Image.new("L", (width, height), 0)  # mode "L" = 8-bit grayscale, all background
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        if len(polygon) >= 3:  # a valid polygon needs at least 3 points
            draw.polygon(polygon, outline=MASK_VALUE, fill=MASK_VALUE)
    return mask


def main() -> None:
    args = parse_args()

    # image_id -> (split, is_positive): our reference for the original split
    split_map = load_split_map(args.splits_dir)

    # Optional: expected size of every image, to detect resized uploads
    expected_sizes = {}
    if args.manifest is not None:
        manifest = pd.read_csv(args.manifest)
        expected_sizes = {
            str(r.image_id): (int(r.width), int(r.height)) for r in manifest.itertuples()
        }

    xml_files = sorted(args.annotations_dir.rglob("*.xml"))
    if not xml_files:
        raise SystemExit(f"No XML files found in {args.annotations_dir}")

    written = {}            # image_id -> XML file that produced the mask
    saved_per_split = Counter()

    for xml_path in xml_files:
        for image_id, width, height, polygons, unsupported in read_cvat_xml(xml_path):

            # Warn about shapes we do not convert (so nothing is dropped silently)
            if unsupported:
                print(f"[WARN] {xml_path.name}: {image_id} has unsupported shapes "
                      f"{dict(unsupported)} (ignored)")

            # The image must belong to one of our train/val/test splits
            if image_id not in split_map:
                print(f"[WARN] {image_id} (in {xml_path.name}) is not in any split CSV; skipped")
                continue
            split, is_positive = split_map[image_id]

            # Negatives need no polygons; their empty masks are made elsewhere
            if not is_positive:
                if polygons:
                    print(f"[WARN] {image_id} is a negative in the CSV but has "
                          f"{len(polygons)} polygons in {xml_path.name}; skipped")
                continue

            # A positive without polygons was probably uploaded but not annotated
            if not polygons:
                print(f"[WARN] {image_id} is a positive but has no {sorted(LABEL_NAMES)} "
                      f"polygons in {xml_path.name}; mask NOT written")
                continue

            # The same image annotated by two people: keep the first, report it
            if image_id in written:
                print(f"[WARN] {image_id} appears in {written[image_id]} and "
                      f"{xml_path.name}; keeping the first one")
                continue

            # Polygon coordinates only make sense at the original image size
            if image_id in expected_sizes and expected_sizes[image_id] != (width, height):
                print(f"[WARN] {image_id}: XML size {(width, height)} differs from "
                      f"the manifest {expected_sizes[image_id]}; skipped")
                continue

            # Draw and save the mask
            mask = polygons_to_mask(polygons, width, height)
            out_path = args.masks_dir / split / f"{image_id}.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            mask.save(out_path)

            written[image_id] = xml_path.name
            saved_per_split[split] += 1

    # ---- Final consistency check: every positive in the splits should have a mask
    missing = sorted(
        image_id for image_id, (_, is_pos) in split_map.items()
        if is_pos == 1 and image_id not in written
    )

    print("\n=== Summary ===")
    for split in SPLITS:
        print(f"{split:5s}: {saved_per_split[split]} positive masks saved")
    print(f"Positives in the splits WITHOUT a mask: {len(missing)}")
    if missing:
        print("  e.g.:", ", ".join(missing[:20]))


if __name__ == "__main__":
    main()
