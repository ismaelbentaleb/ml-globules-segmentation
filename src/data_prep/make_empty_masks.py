"""
Genera máscaras binarias vacías (todo ceros, valor 0) en formato PNG para las
imágenes negativas (is_positive_globules == 0) de train, val y test.
Cada máscara conserva exactamente el alto y ancho de su imagen original.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

DATASET_DIR = Path("data/raw/student_dermoscopy_segmentation_dataset_v1")
SPLITS_DIR = Path("data/splits")
MASKS_DIR = Path("data/masks")

SPLITS = ["train", "val", "test"]


def find_image_path(row: pd.Series, dataset_dir: Path) -> Path:
    """
    Busca la ruta de la imagen usando columnas de ruta si existen en el CSV
    o, en su defecto, buscando `<image_id>` dentro de `dataset_dir / "images"`.
    """
    path_cols = ["image_path", "filepath", "file_path", "rel_path", "path", "img_path"]

    for col in path_cols:
        if col in row and pd.notna(row[col]):
            raw_str = str(row[col]).strip()
            for candidate in [Path(raw_str), dataset_dir / raw_str, dataset_dir / "images" / raw_str]:
                if candidate.is_file():
                    return candidate

    image_id = str(row["image_id"]).strip()
    images_dir = dataset_dir / "images"

    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
        candidate = images_dir / f"{image_id}{ext}"
        if candidate.is_file():
            return candidate

    matches = list(images_dir.glob(f"{image_id}.*"))
    if matches:
        return matches[0]

    raise FileNotFoundError(f"No se encontró la imagen para image_id='{image_id}' en {images_dir}")


def save_empty_mask(image_path: Path, output_mask_path: Path) -> None:
    """
    Lee el tamaño (ancho, alto) de la imagen original y guarda una máscara
    PNG en escala de grises (modo 'L') llena de ceros con forma (alto, ancho).
    """
    with Image.open(image_path) as img:
        width, height = img.size

    empty_mask = np.zeros((height, width), dtype=np.uint8)
    output_mask_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(empty_mask, mode="L").save(output_mask_path)


def generate_masks_for_split(split_name: str, splits_dir: Path, masks_dir: Path, dataset_dir: Path) -> int:
    """Genera las máscaras vacías de todas las filas negativas de un split."""
    split_csv = splits_dir / f"{split_name}.csv"
    if not split_csv.is_file():
        raise FileNotFoundError(f"No se encontró el archivo {split_csv}")

    df = pd.read_csv(split_csv)
    if "is_positive_globules" not in df.columns:
        raise ValueError(f"Falta la columna 'is_positive_globules' en {split_csv}")

    neg_df = df[df["is_positive_globules"] == 0].copy()
    count = 0

    for _, row in neg_df.iterrows():
        image_id = str(row["image_id"]).strip()
        img_path = find_image_path(row, dataset_dir)
        mask_path = masks_dir / split_name / f"{image_id}.png"
        save_empty_mask(img_path, mask_path)
        count += 1

    print(f"[{split_name:5s}] {count:3d} máscaras vacías guardadas en {masks_dir / split_name}")
    return count


def main() -> None:
    """Ejecuta la generación de máscaras vacías para train, val y test."""
    total = 0
    for split_name in SPLITS:
        total += generate_masks_for_split(split_name, SPLITS_DIR, MASKS_DIR, DATASET_DIR)

    print(f"[OK] Total de máscaras vacías generadas: {total}")


if __name__ == "__main__":
    main()
