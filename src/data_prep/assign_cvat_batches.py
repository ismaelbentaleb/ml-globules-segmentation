"""
Cuenta todas las imágenes en `data/positive_images/{train,val,test}` y las
reparte equitativamente entre ISMA, LICEA y TONY copiándolas en:
  data/positive_images/mask/<PERSONA>/
También guarda un CSV de asignación para tener trazabilidad del split original.
"""

from pathlib import Path
import random
import shutil
import pandas as pd

POS_DIR = Path("data/positive_images")
OUT_BASE = POS_DIR / "mask"
PEOPLE = ["ISMA", "LICEA", "TONY"]
SPLITS = ["train", "val", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
SEED = 42


def collect_images(pos_dir: Path, splits: list[str]) -> list[dict]:
    """Recoge todas las imágenes válidas de las carpetas de splits indicadas."""
    records = []
    for split_name in splits:
        split_dir = pos_dir / split_name
        if not split_dir.is_dir():
            continue
        for p in sorted(split_dir.iterdir()):
            if p.is_file() and p.suffix in IMG_EXTS:
                records.append({
                    "image_id": p.stem,
                    "filename": p.name,
                    "source_split": split_name,
                    "src_path": str(p),
                })
    return records


def main() -> None:
    """Reparte las imágenes de forma equilibrada entre ISMA, LICEA y TONY."""
    records = collect_images(POS_DIR, SPLITS)
    if not records:
        raise FileNotFoundError(f"No se encontraron imágenes en {POS_DIR}")

    rng = random.Random(SEED)
    shuffled = records.copy()
    rng.shuffle(shuffled)

    # Reparto round-robin para que la diferencia entre personas sea como mucho de 1 imagen
    assignments = {person: [] for person in PEOPLE}
    for idx, rec in enumerate(shuffled):
        person = PEOPLE[idx % len(PEOPLE)]
        rec_copy = dict(rec)
        rec_copy["assignee"] = person
        assignments[person].append(rec_copy)

    all_rows = []
    for person in PEOPLE:
        person_dir = OUT_BASE / person
        person_dir.mkdir(parents=True, exist_ok=True)
        for rec in assignments[person]:
            src = Path(rec["src_path"])
            dst = person_dir / src.name
            shutil.copy2(src, dst)
            rec["assigned_path"] = str(dst)
            all_rows.append(rec)

    log_csv = OUT_BASE / "cvat_assignments.csv"
    pd.DataFrame(all_rows).drop(columns=["src_path"]).to_csv(log_csv, index=False)

    print(f"[OK] Total de imágenes contadas y repartidas: {len(records)}")
    for person in PEOPLE:
        n_imgs = len(assignments[person])
        by_split = {
            s: sum(1 for r in assignments[person] if r["source_split"] == s)
            for s in SPLITS
        }
        print(
            f"  - {person:5s}: {n_imgs:3d} imágenes -> {OUT_BASE / person} "
            f"(train={by_split['train']}, val={by_split['val']}, test={by_split['test']})"
        )
    print(f"[OK] Registro guardado en {log_csv}")


if __name__ == "__main__":
    main()
