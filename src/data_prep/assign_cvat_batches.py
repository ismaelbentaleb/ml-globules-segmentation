"""Distribute positive images evenly across team annotators and log split provenance."""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import pandas as pd

DEFAULT_POS_DIR = Path("data/positive_images")
DEFAULT_PEOPLE = ["ISMA", "LICEA", "TONY"]
SPLITS = ("train", "val", "test")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pos-dir", type=Path, default=DEFAULT_POS_DIR)
    parser.add_argument("--out-dir", type=Path, default=None, help="Defaults to <pos-dir>/mask")
    parser.add_argument("--people", nargs="+", default=DEFAULT_PEOPLE)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def collect_images(pos_dir: Path, splits: tuple[str, ...]) -> list[dict]:
    """Collect all valid images from ``pos_dir / <split>``."""
    records = []
    for split_name in splits:
        split_dir = pos_dir / split_name
        if not split_dir.is_dir():
            continue
        for path in sorted(split_dir.iterdir()):
            if path.is_file() and path.suffix in IMG_EXTS:
                records.append(
                    {
                        "image_id": path.stem,
                        "filename": path.name,
                        "source_split": split_name,
                        "src_path": str(path),
                    }
                )
    return records


def main() -> None:
    args = parse_args()
    out_base = args.out_dir or (args.pos_dir / "mask")

    records = collect_images(args.pos_dir, SPLITS)
    if not records:
        raise FileNotFoundError(f"No images found in {args.pos_dir}")

    rng = random.Random(args.seed)
    shuffled = records.copy()
    rng.shuffle(shuffled)

    # Round-robin assignment ensures counts differ by at most 1 image per annotator.
    assignments = {person: [] for person in args.people}
    for idx, rec in enumerate(shuffled):
        person = args.people[idx % len(args.people)]
        rec_copy = dict(rec)
        rec_copy["assignee"] = person
        assignments[person].append(rec_copy)

    all_rows = []
    for person in args.people:
        person_dir = out_base / person
        person_dir.mkdir(parents=True, exist_ok=True)
        for rec in assignments[person]:
            src = Path(rec["src_path"])
            dst = person_dir / src.name
            shutil.copy2(src, dst)
            rec["assigned_path"] = str(dst)
            all_rows.append(rec)

    log_csv = out_base / "cvat_assignments.csv"
    pd.DataFrame(all_rows).drop(columns=["src_path"]).to_csv(log_csv, index=False)

    print(f"[OK] Total images distributed: {len(records)}")
    for person in args.people:
        n_imgs = len(assignments[person])
        by_split = {s: sum(1 for r in assignments[person] if r["source_split"] == s) for s in SPLITS}
        print(
            f"  - {person:5s}: {n_imgs:3d} images -> {out_base / person} "
            f"(train={by_split['train']}, val={by_split['val']}, test={by_split['test']})"
        )
    print(f"[OK] Assignment log saved to {log_csv}")


if __name__ == "__main__":
    main()
