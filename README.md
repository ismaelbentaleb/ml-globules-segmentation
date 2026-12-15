# Dermoscopic Globule Segmentation

Binary semantic segmentation pipeline for detecting melanocytic **globules** in dermoscopy images, developed for the Machine Learning project at **Universitat de Girona** (Ismael Bentaleb, Antonio Sandoval, Alice Matranga).

## Overview

- **Task**: Pixel-level binary segmentation (`globule` vs. `background`) from manual CVAT polygon annotations across a balanced, group-stratified subset of **326 images** (155 positive, 171 negative; 229 train / 48 val / 49 test).
- **Annotation unification**: Morphological closing (`6%` of the longest image side) aligns single-dot annotations with region-level annotations (`unify_tony_masks.py`).
- **Preprocessing & ablation**: Aspect-preserving letterbox resize (`512x512`), hair-removal comparison (classical black-hat baseline vs. DermoHairNet + Telea inpainting), and luminance-only **CLAHE** on the CIELAB `L*` channel (`clipLimit=2.0`, `8x8` tiles).
- **Models & losses**: U-Net (`resnet34`, `efficientnet-b2`) and DeepLabV3+ (`resnet34`) via `segmentation_models_pytorch`, comparing `0.5 BCE + 0.5 Dice` against `0.3 BCE + 0.7 Tversky (alpha=0.7, beta=0.3)`, plus validation-calibrated post-processing (threshold `tau` and minimum connected-component area `A_min`).

## Repository Structure

```text
ml-globules-segmentation/
├── annotations/                     # CVAT v1.1 XML exports & hair pilot CSV
│   ├── annotations_alice.xml
│   ├── annotations_isma.xml
│   ├── annotations_tony.xml
│   └── hair_pilot/
│       └── hair_interference.csv
├── notebooks/
│   └── globule_segmentation_experiments.ipynb   # Colab/local benchmark notebook
├── src/
│   ├── utils.py                     # Shared image lookup and seeding helpers
│   ├── data_prep/
│   │   ├── split_dataset.py         # Group-aware balanced train/val/test splits
│   │   ├── extract_positive_images.py
│   │   ├── assign_cvat_batches.py
│   │   ├── make_empty_masks.py      # All-zero masks for negative images
│   │   ├── cvat_to_masks.py         # CVAT XML polygons -> binary PNG masks
│   │   └── unify_tony_masks.py      # Morphological closing for style unification
│   ├── preprocessing/
│   │   ├── hair_removal.py          # Classical black-hat + Telea baseline
│   │   ├── dermohairnet_batch.py    # Learned DermoHairNet + Telea pipeline
│   │   └── evaluate_hair_masks.py   # Hair-mask Precision / Recall / IoU / Dice
│   └── modeling/
│       ├── dataset.py               # Letterbox, L*-CLAHE, Albumentations, Dataset
│       ├── models.py                # U-Net and DeepLabV3+ builders
│       ├── losses.py                # BCE+Dice and BCE+Tversky
│       ├── metrics.py               # Dice, IoU, negative FP rate, PP calibration
│       └── train_benchmark.py       # Reproducible Phase 2 benchmark CLI
├── STATEMENT/                       # Course project statement & references
├── requirements.txt
└── .gitignore
```

## Setup

Install dependencies from the repository root:

```bash
pip install -r requirements.txt
```

Place the raw dataset under `data/raw/student_dermoscopy_segmentation_dataset_v1/` (ignored by git).

## Reproducing the Pipeline

Run all commands from the **repository root**:

1. **Create group-aware stratified splits** (`data/splits/{train,val,test}.csv`):
   ```bash
   python src/data_prep/split_dataset.py
   ```
2. **Generate empty masks for negative images**:
   ```bash
   python src/data_prep/make_empty_masks.py
   ```
3. **Convert CVAT polygon annotations to binary masks**:
   ```bash
   python src/data_prep/cvat_to_masks.py \
       --annotations-dir annotations \
       --splits-dir data/splits \
       --masks-dir data/masks \
       --manifest data/raw/student_dermoscopy_segmentation_dataset_v1/metadata/student_manifest.csv
   ```
4. **Unify annotation granularity via morphological closing**:
   ```bash
   python src/data_prep/unify_tony_masks.py \
       --annotations-xml annotations/annotations_tony.xml \
       --masks-dir data/masks \
       --out-dir data/masks_unified
   ```
5. **(Optional) Hair removal ablation**:
   ```bash
   python src/preprocessing/hair_removal.py \
       --input-dir data/raw/student_dermoscopy_segmentation_dataset_v1/images \
       --output-dir data/processed_hairless \
       --hair-mask-dir data/hair_masks
   ```
6. **Run the Phase 2 benchmark & calibration** (or use `notebooks/globule_segmentation_experiments.ipynb` on Colab):
   ```bash
   python src/modeling/train_benchmark.py
   ```

## Main Results (Held-out Test Set, 512x512)

| Configuration | Hairless | CLAHE (`L*`) | Loss | Test Dice (`tau=0.5`) | Test FP (`tau=0.5`) | Calibrated `(tau, A_min)` | Final Test Dice | Final Test FP |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| U-Net (ResNet34) Baseline | No | No | BCE+Dice | 0.239 | 0.58 | `(0.35, 50)` | 0.246 | 0.58 |
| **U-Net (ResNet34) + CLAHE** | **No** | **Yes** | **BCE+Dice** | **0.265** | **0.42** | **`(0.70, 50)`** | **0.274** | **0.42** |
| U-Net (ResNet34) + Hairless | Yes | No | BCE+Dice | 0.203 | 0.69 | `(0.35, 25)` | 0.199 | 0.73 |
| U-Net (ResNet34) + Hairless + CLAHE | Yes | Yes | BCE+Dice | 0.197 | 0.81 | `(0.40, 50)` | 0.210 | 0.88 |
| U-Net (ResNet34) + Tversky | No | Yes | BCE+Tversky | 0.243 | 0.73 | `(0.60, 25)` | 0.246 | 0.73 |
| U-Net (EfficientNet-B2) | No | Yes | BCE+Dice | 0.223 | 0.58 | `(0.45, 50)` | 0.226 | 0.58 |
| DeepLabV3+ (ResNet34) | No | Yes | BCE+Dice | 0.230 | 0.73 | `(0.40, 0)` | 0.226 | 0.73 |

## Simple Baseline (Colab notebook)

`notebooks/baseline_unet_colab_refactored.ipynb` trains a simple reference model:
U-Net with a pretrained ResNet18 encoder, 256x256 letterbox input, BCE + Dice loss,
Adam (lr 3e-4), 20 epochs. The best epoch is chosen on validation Dice; the test
split is evaluated once at the end. The data pipeline and metrics are in
`notebooks/globule_utils.py`, which must sit next to the notebook (or in
`MyDrive/ML_Project` on Colab).

Experiments are selected with two switches in the config cell
(`USE_HAIRLESS`, `USE_UNIFIED_MASKS`). Weights, `metrics.json` and the predicted
masks are saved in `results/<experiment name>/`.

Expected data layout (not included in the repository):
`data/raw/student_dermoscopy_segmentation_dataset_v1/images`, `data/splits`,
`data/masks`, `data/masks_unified` (and `data/hairless_ds` for hair-removed images).

| Configuration | Val Dice | Test Dice |
| :--- | :---: | :---: |
| U-Net (ResNet18), 256 px, raw images, unified masks | 0.227 | 0.257 |

Single run on 23 positive test images: results vary by about 0.05 Dice between
reruns.
