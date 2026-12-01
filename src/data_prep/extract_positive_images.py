"""
Copia las imágenes con glóbulos (is_positive_globules == 1) desde el dataset
original a carpetas organizadas por partición en `data/positive_images/<split>/`
para facilitar la revisión visual conjunta del equipo.
"""

from pathlib import Path
import shutil
import pandas as pd

from make_empty_masks import find_image_path

DATASET_DIR = Path("data/raw/student_dermoscopy_segmentation_dataset_v1")
SPLITS_DIR = Path("data/splits")
OUT_DIR = Path("data/positive_images")
SPLITS = ["train", "val", "test"]


def extract_positives_for_split(
    split_name: str,
    splits_dir: Path,
    dataset_dir: Path,
    out_dir: Path,
) -> int:
    """Copia las imágenes positivas de un split concreto a su subcarpeta."""
    split_csv = splits_dir / f"{split_name}.csv"
    if not split_csv.is_file():
        raise FileNotFoundError(f"No se encontró el archivo {split_csv}")

    df = pd.read_csv(split_csv)
    pos_df = df[df["is_positive_globules"] == 1].copy()

    split_out_dir = out_dir / split_name
    split_out_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for _, row in pos_df.iterrows():
        src_path = find_image_path(row, dataset_dir)
        dst_path = split_out_dir / src_path.name
        shutil.copy2(src_path, dst_path)
        copied += 1

    print(f"[{split_name:5s}] {copied:3d} imágenes positivas copiadas -> {split_out_dir}")
    return copied


def main() -> None:
    """Ejecuta la extracción de imágenes positivas para train, val y test."""
    total = 0
    for split_name in SPLITS:
        total += extract_positives_for_split(split_name, SPLITS_DIR, DATASET_DIR, OUT_DIR)

    print(f"[OK] Total de imágenes positivas separadas: {total}")


if __name__ == "__main__":
    main()
