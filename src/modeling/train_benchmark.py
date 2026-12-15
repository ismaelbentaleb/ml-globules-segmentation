"""Reproducible Phase 2 benchmark training, post-processing calibration, and plotting."""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.modeling.dataset import GlobuleDataset, letterbox
from src.modeling.losses import build_loss
from src.modeling.metrics import (
    evaluate_predictions,
    filter_small_components,
    grid_search_postprocessing,
    predict_loader,
)
from src.modeling.models import build_model
from src.utils import seed_everything

BENCHMARK_EXPERIMENTS = [
    {
        "exp_id": "1_Baseline_Raw_NoCLAHE",
        "desc": "U-Net R34 Baseline (Raw)",
        "hairless": False,
        "clahe": False,
        "arch": "Unet",
        "encoder": "resnet34",
        "loss": "bce_dice",
        "lr": 3e-4,
        "wd": 1e-4,
        "epochs": 35,
    },
    {
        "exp_id": "2_Raw_CLAHE",
        "desc": "U-Net R34 + CLAHE",
        "hairless": False,
        "clahe": True,
        "arch": "Unet",
        "encoder": "resnet34",
        "loss": "bce_dice",
        "lr": 3e-4,
        "wd": 1e-3,
        "epochs": 35,
    },
    {
        "exp_id": "3_Hairless_NoCLAHE",
        "desc": "U-Net R34 + Hairless",
        "hairless": True,
        "clahe": False,
        "arch": "Unet",
        "encoder": "resnet34",
        "loss": "bce_dice",
        "lr": 3e-4,
        "wd": 1e-3,
        "epochs": 35,
    },
    {
        "exp_id": "4_Hairless_CLAHE",
        "desc": "U-Net R34 + Hairless + CLAHE",
        "hairless": True,
        "clahe": True,
        "arch": "Unet",
        "encoder": "resnet34",
        "loss": "bce_dice",
        "lr": 3e-4,
        "wd": 1e-3,
        "epochs": 35,
    },
    {
        "exp_id": "5_Unet_R34_Tversky",
        "desc": "U-Net R34 + Tversky",
        "hairless": False,
        "clahe": True,
        "arch": "Unet",
        "encoder": "resnet34",
        "loss": "bce_tversky",
        "lr": 3e-4,
        "wd": 1e-3,
        "epochs": 35,
    },
    {
        "exp_id": "6_Unet_EffNetB2_BCEDice",
        "desc": "U-Net EfficientNet-B2",
        "hairless": False,
        "clahe": True,
        "arch": "Unet",
        "encoder": "efficientnet-b2",
        "loss": "bce_dice",
        "lr": 2e-4,
        "wd": 1e-3,
        "epochs": 35,
    },
    {
        "exp_id": "7_DeepLabV3Plus_R34",
        "desc": "DeepLabV3+ ResNet34",
        "hairless": False,
        "clahe": True,
        "arch": "DeepLabV3Plus",
        "encoder": "resnet34",
        "loss": "bce_dice",
        "lr": 2e-4,
        "wd": 1e-3,
        "epochs": 35,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/student_dermoscopy_segmentation_dataset_v1"),
    )
    parser.add_argument("--hairless-dir", type=Path, default=Path("data/hairless_ds"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--masks-dir", type=Path, default=Path("data/masks_unified"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/benchmark"))
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        help="Optional subset of exp_id values to run (defaults to all 7 benchmark runs).",
    )
    return parser.parse_args()


def train_single_experiment(
    cfg: dict,
    loaders: dict[str, DataLoader],
    device: str,
    seed: int,
    ckpt_path: Path,
) -> tuple[dict, dict]:
    """Train one experiment, select best checkpoint on validation Dice, and evaluate test once."""
    t0 = time.time()
    seed_everything(seed)

    model = build_model(cfg["arch"], cfg["encoder"]).to(device)
    criterion = build_loss(cfg["loss"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"], eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    best_val_dice = -1.0
    best_weights = None

    for _ in range(1, cfg["epochs"] + 1):
        model.train()
        for imgs, masks, _, _ in loaders["train"]:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        val_probs, val_masks = predict_loader(model, loaders["val"], device)
        val_dice, _, _ = evaluate_predictions(val_probs, val_masks, thr=0.5, min_area=0)
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_weights = copy.deepcopy(model.state_dict())

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_weights, ckpt_path)
    model.load_state_dict(best_weights)

    val_probs, val_masks = predict_loader(model, loaders["val"], device)
    val_dice_05, _, _ = evaluate_predictions(val_probs, val_masks, thr=0.5, min_area=0)
    best_thr, best_area, _ = grid_search_postprocessing(val_probs, val_masks)

    test_probs, test_masks = predict_loader(model, loaders["test"], device)
    t_dice_05, t_iou_05, t_fp_05 = evaluate_predictions(test_probs, test_masks, thr=0.5, min_area=0)
    t_dice_opt, t_iou_opt, t_fp_opt = evaluate_predictions(
        test_probs, test_masks, thr=best_thr, min_area=best_area
    )

    elapsed_min = (time.time() - t0) / 60.0
    print(
        f"  [{cfg['exp_id']}] {elapsed_min:.1f} min | Val Dice={val_dice_05:.4f} | "
        f"Test(0.5) Dice={t_dice_05:.4f} FP={t_fp_05:.2f} | "
        f"Test(thr={best_thr}, area={best_area}) Dice={t_dice_opt:.4f} IoU={t_iou_opt:.4f} FP={t_fp_opt:.2f}"
    )

    row = {
        "exp_id": cfg["exp_id"],
        "experiment": cfg["desc"],
        "arch": cfg["arch"],
        "encoder": cfg["encoder"],
        "hairless": cfg["hairless"],
        "clahe": cfg["clahe"],
        "loss": cfg["loss"],
        "val_dice_05": round(val_dice_05, 4),
        "test_dice_05": round(t_dice_05, 4),
        "test_iou_05": round(t_iou_05, 4),
        "test_fp_05": round(t_fp_05, 4),
        "opt_thr": best_thr,
        "opt_area": best_area,
        "test_dice_opt": round(t_dice_opt, 4),
        "test_iou_opt": round(t_iou_opt, 4),
        "test_fp_opt": round(t_fp_opt, 4),
    }
    artifacts = {
        "cfg": cfg,
        "thr": best_thr,
        "area": best_area,
        "test_probs": test_probs,
    }
    return row, artifacts


def save_metrics_plot(df_final: pd.DataFrame, out_path: Path) -> None:
    """Save bar charts comparing Test Dice and negative-image FP rate across experiments."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    x = np.arange(len(df_final))
    width = 0.35

    axes[0].bar(x - width / 2, df_final["test_dice_05"], width, label="Dice (thr=0.5)", color="#4C72B0")
    axes[0].bar(x + width / 2, df_final["test_dice_opt"], width, label="Dice (Calibrated PP)", color="#55A868")
    axes[0].set_ylabel("Dice Score (Positives)")
    axes[0].set_title("Test Dice Score Across Configurations")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_final["experiment"], rotation=30, ha="right")
    axes[0].set_ylim(0, max(float(df_final["test_dice_opt"].max()) + 0.08, 0.4))
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    axes[1].bar(x - width / 2, df_final["test_fp_05"], width, label="FP Rate (thr=0.5)", color="#C44E52")
    axes[1].bar(x + width / 2, df_final["test_fp_opt"], width, label="FP Rate (Calibrated PP)", color="#DD8452")
    axes[1].set_ylabel("False-Positive Rate (Negatives)")
    axes[1].set_title("Test False-Positive Rate (Lower is Better)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_final["experiment"], rotation=30, ha="right")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def save_qualitative_grid(
    test_df: pd.DataFrame,
    raw_dir: Path,
    masks_dir: Path,
    img_size: int,
    saved_models_info: dict[str, dict],
    out_path: Path,
    n_examples: int = 3,
) -> None:
    """Save side-by-side ground truth vs model prediction overlays on positive test images."""
    pos_indices = test_df.index[test_df["is_positive_globules"] == 1].tolist()[:n_examples]
    preferred = [
        "1_Baseline_Raw_NoCLAHE",
        "2_Raw_CLAHE",
        "4_Hairless_CLAHE",
        "6_Unet_EffNetB2_BCEDice",
        "7_DeepLabV3Plus_R34",
    ]
    selected_exps = [exp_id for exp_id in preferred if exp_id in saved_models_info]
    if not pos_indices or not selected_exps:
        return

    fig, axes = plt.subplots(
        len(pos_indices),
        len(selected_exps) + 1,
        figsize=(3.5 * (len(selected_exps) + 1), 3.5 * len(pos_indices)),
    )
    axes = np.atleast_2d(axes)

    for row_idx, img_idx in enumerate(pos_indices):
        image_id = str(test_df.loc[img_idx, "image_id"]).strip()
        raw_img = Image.open(raw_dir / "images" / f"{image_id}.jpg").convert("RGB")
        gt_mask = Image.open(masks_dir / "test" / f"{image_id}.png").convert("L")
        raw_img, gt_mask = letterbox(raw_img, gt_mask, img_size)
        img_np = np.array(raw_img)
        gt_np = (np.array(gt_mask) > 0).astype(np.uint8)

        ax0 = axes[row_idx, 0]
        ax0.imshow(img_np)
        ax0.contour(gt_np, colors="lime", linewidths=1.2)
        ax0.set_title(f"{image_id}\nGround Truth (Green)" if row_idx == 0 else image_id, fontsize=10)
        ax0.axis("off")

        for col_idx, exp_id in enumerate(selected_exps, start=1):
            info = saved_models_info[exp_id]
            prob = info["test_probs"][img_idx, 0]
            pred = filter_small_components((prob >= info["thr"]).astype(np.uint8), info["area"])

            ax = axes[row_idx, col_idx]
            ax.imshow(img_np)
            ax.contour(gt_np, colors="lime", linewidths=1.0)
            overlay = np.zeros((*pred.shape, 4), dtype=np.float32)
            overlay[pred == 1] = [1.0, 0.0, 0.0, 0.45]
            ax.imshow(overlay)
            if row_idx == 0:
                ax.set_title(info["cfg"]["desc"], fontsize=10)
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    splits = {name: pd.read_csv(args.splits_dir / f"{name}.csv") for name in ("train", "val", "test")}
    experiments = BENCHMARK_EXPERIMENTS
    if args.experiments:
        wanted = set(args.experiments)
        experiments = [cfg for cfg in BENCHMARK_EXPERIMENTS if cfg["exp_id"] in wanted]
        if not experiments:
            raise SystemExit(f"No matching experiments found for {sorted(wanted)}")

    cached_loaders: dict[tuple[bool, bool], dict[str, DataLoader]] = {}

    def get_loaders(hairless: bool, clahe: bool) -> dict[str, DataLoader]:
        key = (hairless, clahe)
        if key not in cached_loaders:
            ds_dir = args.hairless_dir if hairless else args.raw_dir
            datasets = {
                s: GlobuleDataset(
                    splits[s], s, ds_dir, args.masks_dir, args.img_size, train=(s == "train"), use_clahe=clahe
                )
                for s in ("train", "val", "test")
            }
            cached_loaders[key] = {
                s: DataLoader(
                    datasets[s],
                    batch_size=args.batch_size,
                    shuffle=(s == "train"),
                    num_workers=args.num_workers,
                    pin_memory=(device == "cuda"),
                )
                for s in ("train", "val", "test")
            }
        return cached_loaders[key]

    summary_rows = []
    saved_models_info: dict[str, dict] = {}
    for idx, cfg in enumerate(experiments, start=1):
        print(f"\n[{idx}/{len(experiments)}] Running {cfg['desc']} ({cfg['exp_id']}) on {device}")
        row, artifacts = train_single_experiment(
            cfg=cfg,
            loaders=get_loaders(cfg["hairless"], cfg["clahe"]),
            device=device,
            seed=args.seed,
            ckpt_path=args.output_dir / f"{cfg['exp_id']}.pt",
        )
        summary_rows.append(row)
        saved_models_info[cfg["exp_id"]] = artifacts

    df_final = pd.DataFrame(summary_rows)
    csv_path = args.output_dir / "benchmark_results.csv"
    df_final.to_csv(csv_path, index=False)
    print(f"\nSaved benchmark table -> {csv_path}")
    print(df_final.to_string(index=False))

    save_metrics_plot(df_final, args.output_dir / "metrics_comparison.png")
    save_qualitative_grid(
        test_df=splits["test"].reset_index(drop=True),
        raw_dir=args.raw_dir,
        masks_dir=args.masks_dir,
        img_size=args.img_size,
        saved_models_info=saved_models_info,
        out_path=args.output_dir / "qualitative_comparison.png",
    )


if __name__ == "__main__":
    main()
