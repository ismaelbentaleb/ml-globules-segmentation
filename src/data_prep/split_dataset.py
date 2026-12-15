"""Build balanced, group-aware train/val/test splits for globule segmentation.

Filters the source dataset for valid ``globules__regular`` / ``globules__irregular``
labels, selects a class-balanced subset without splitting ``split_group_id`` groups,
partitions into train (~70%), val (~15%), and test (~15%), marks an initial pilot
subset within train, and verifies zero image or group leakage across splits.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATASET_DIR = Path("data/raw/student_dermoscopy_segmentation_dataset_v1")
DEFAULT_OUT_DIR = Path("data/splits")

SEED = 42
TARGET_POS = 150
TARGET_NEG = 150
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
N_PILOT = 20
GLOBULE_COLS = ["globules__regular", "globules__irregular"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--target-pos", type=int, default=TARGET_POS)
    parser.add_argument("--target-neg", type=int, default=TARGET_NEG)
    parser.add_argument("--train-ratio", type=float, default=TRAIN_RATIO)
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    parser.add_argument("--n-pilot", type=int, default=N_PILOT)
    return parser.parse_args()


def load_and_merge_metadata(dataset_dir: Path) -> pd.DataFrame:
    """Load concept labels and manifest, merge on ``image_id``, and define binary target."""
    labels_path = dataset_dir / "metadata" / "image_level_concept_labels.csv"
    manifest_path = dataset_dir / "metadata" / "student_manifest.csv"

    labels_df = pd.read_csv(labels_path)
    manifest_df = pd.read_csv(manifest_path)

    for col in GLOBULE_COLS:
        if col not in labels_df.columns:
            raise ValueError(
                f"Missing column '{col}' in {labels_path}. Available: {list(labels_df.columns)}"
            )

    if "image_id" not in labels_df.columns or "image_id" not in manifest_df.columns:
        raise ValueError("Missing 'image_id' column in labels or manifest CSV.")
    if "split_group_id" not in manifest_df.columns:
        raise ValueError(f"Missing 'split_group_id' column in {manifest_path}.")

    df = labels_df.merge(manifest_df, on="image_id", how="inner")
    df = df.drop_duplicates(subset=["image_id"]).reset_index(drop=True)

    is_pos = df[GLOBULE_COLS].eq(1).any(axis=1)
    is_neg = df[GLOBULE_COLS].eq(0).all(axis=1)

    clean_df = df[is_pos | is_neg].copy()
    clean_df["is_positive_globules"] = is_pos.loc[clean_df.index].astype(int)

    total_pos = int((clean_df["is_positive_globules"] == 1).sum())
    total_neg = int((clean_df["is_positive_globules"] == 0).sum())
    print(f"[Full dataset] Valid positives: {total_pos} | Valid negatives: {total_neg}")
    return clean_df


def select_balanced_groups(
    df: pd.DataFrame,
    target_pos: int,
    target_neg: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Randomly select whole ``split_group_id`` groups up to target pos/neg counts."""
    group_summary = (
        df.groupby("split_group_id", dropna=False)
        .agg(n_imgs=("image_id", "count"), n_pos=("is_positive_globules", "sum"))
        .reset_index()
    )
    group_summary["n_neg"] = group_summary["n_imgs"] - group_summary["n_pos"]

    shuffled_idx = rng.permutation(len(group_summary))
    group_summary = group_summary.iloc[shuffled_idx].reset_index(drop=True)

    selected_gids = []
    acc_pos = 0
    acc_neg = 0

    for _, row in group_summary.iterrows():
        need_pos = acc_pos < target_pos
        need_neg = acc_neg < target_neg
        if not need_pos and not need_neg:
            break

        row_pos = int(row["n_pos"])
        row_neg = int(row["n_neg"])
        if row_pos > 0 and row_neg == 0 and not need_pos:
            continue
        if row_neg > 0 and row_pos == 0 and not need_neg:
            continue

        selected_gids.append(row["split_group_id"])
        acc_pos += row_pos
        acc_neg += row_neg

    selected_df = df[df["split_group_id"].isin(selected_gids)].copy()
    print(
        f"[Selected subset] Total={len(selected_df)} "
        f"(pos={int((selected_df['is_positive_globules'] == 1).sum())}, "
        f"neg={int((selected_df['is_positive_globules'] == 0).sum())}) "
        f"across {len(selected_gids)} groups."
    )
    return selected_df


def assign_groups_to_splits(
    selected_df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Assign each ``split_group_id`` intact to train, val, or test matching class quotas."""
    groups = (
        selected_df.groupby("split_group_id", dropna=False)
        .agg(
            n_pos=("is_positive_globules", "sum"),
            n_neg=("is_positive_globules", lambda s: int((s == 0).sum())),
        )
        .reset_index()
    )

    # Sort larger groups first with small random tie-breaking so quotas fit cleanly.
    groups["_score"] = (groups["n_pos"] + groups["n_neg"]) + rng.random(len(groups)) * 0.01
    groups = groups.sort_values("_score", ascending=False).drop(columns=["_score"]).reset_index(drop=True)

    total_pos = int(groups["n_pos"].sum())
    total_neg = int(groups["n_neg"].sum())
    split_names = ("train", "val", "test")

    quotas = {
        "train": {"pos": total_pos * train_ratio, "neg": total_neg * train_ratio},
        "val": {"pos": total_pos * val_ratio, "neg": total_neg * val_ratio},
        "test": {
            "pos": total_pos * (1.0 - train_ratio - val_ratio),
            "neg": total_neg * (1.0 - train_ratio - val_ratio),
        },
    }
    current = {s: {"pos": 0, "neg": 0} for s in split_names}
    group_to_split = {}

    def split_deficit(split_name: str, add_p: int, add_n: int) -> float:
        rem_p = quotas[split_name]["pos"] - (current[split_name]["pos"] + add_p)
        rem_n = quotas[split_name]["neg"] - (current[split_name]["neg"] + add_n)
        pen_p = abs(rem_p) if rem_p >= 0 else abs(rem_p) * 1.5
        pen_n = abs(rem_n) if rem_n >= 0 else abs(rem_n) * 1.5
        return pen_p + pen_n

    for _, row in groups.iterrows():
        gid = row["split_group_id"]
        g_pos = int(row["n_pos"])
        g_neg = int(row["n_neg"])

        best_split = min(
            split_names,
            key=lambda s: split_deficit(s, g_pos, g_neg)
            + sum(split_deficit(other, 0, 0) for other in split_names if other != s),
        )
        group_to_split[gid] = best_split
        current[best_split]["pos"] += g_pos
        current[best_split]["neg"] += g_neg

    result_df = selected_df.copy()
    result_df["split"] = result_df["split_group_id"].map(group_to_split)
    return result_df


def mark_pilot_subset(train_df: pd.DataFrame, n_pilot: int) -> pd.DataFrame:
    """Flag a balanced ``n_pilot`` subset inside ``train`` for annotation calibration."""
    df = train_df.copy()
    df["is_pilot"] = 0
    if n_pilot <= 0 or len(df) == 0:
        return df

    actual_pilot = min(n_pilot, len(df))
    half = actual_pilot // 2
    pos_indices = df[df["is_positive_globules"] == 1].index[:half]
    neg_indices = df[df["is_positive_globules"] == 0].index[:half]
    pilot_indices = pos_indices.union(neg_indices)

    if len(pilot_indices) < actual_pilot:
        remaining = df.index.difference(pilot_indices)[: (actual_pilot - len(pilot_indices))]
        pilot_indices = pilot_indices.union(remaining)

    df.loc[pilot_indices, "is_pilot"] = 1
    return df


def verify_no_leakage(split_dfs: dict[str, pd.DataFrame]) -> None:
    """Ensure zero ``image_id`` or ``split_group_id`` overlap across splits."""
    names = list(split_dfs.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap_imgs = set(split_dfs[a]["image_id"]) & set(split_dfs[b]["image_id"])
            overlap_groups = set(split_dfs[a]["split_group_id"]) & set(split_dfs[b]["split_group_id"])
            if overlap_imgs:
                raise AssertionError(f"image_id leakage between {a} and {b}: {overlap_imgs}")
            if overlap_groups:
                raise AssertionError(f"split_group_id leakage between {a} and {b}: {overlap_groups}")

    print("[Verification OK] Zero image_id or split_group_id overlap across train, val, and test.")


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    clean_df = load_and_merge_metadata(args.dataset_dir)
    selected_df = select_balanced_groups(clean_df, args.target_pos, args.target_neg, rng)
    assigned_df = assign_groups_to_splits(selected_df, args.train_ratio, args.val_ratio, rng)

    saved_splits: dict[str, pd.DataFrame] = {}
    for split_name in ("train", "val", "test"):
        part_df = assigned_df[assigned_df["split"] == split_name].copy()
        part_df = part_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

        if split_name == "train":
            part_df = mark_pilot_subset(part_df, n_pilot=args.n_pilot)
            pilot_df = part_df[part_df["is_pilot"] == 1].copy()
            pilot_csv = args.out_dir / "pilot_from_train.csv"
            pilot_df.to_csv(pilot_csv, index=False)
            print(
                f"[pilot] total={len(pilot_df):2d} "
                f"(pos={int((pilot_df['is_positive_globules'] == 1).sum()):2d}, "
                f"neg={int((pilot_df['is_positive_globules'] == 0).sum()):2d}) -> {pilot_csv}"
            )

        out_csv = args.out_dir / f"{split_name}.csv"
        part_df.to_csv(out_csv, index=False)
        saved_splits[split_name] = part_df

        n_pos = int((part_df["is_positive_globules"] == 1).sum())
        n_neg = int((part_df["is_positive_globules"] == 0).sum())
        n_groups = int(part_df["split_group_id"].nunique(dropna=False))
        print(f"[{split_name:5s}] total={len(part_df):3d} (pos={n_pos:3d}, neg={n_neg:3d}) groups={n_groups:2d} -> {out_csv}")

    verify_no_leakage(saved_splits)


if __name__ == "__main__":
    main()
