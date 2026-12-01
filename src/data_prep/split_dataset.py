"""
Script reproducible para filtrar imágenes de Globules (positivas y negativas),
seleccionar un subconjunto equilibrado respetando `split_group_id` y dividirlo
en train, val y test de forma equilibrada por clase (incluyendo piloto en train).
"""

from pathlib import Path
import numpy as np
import pandas as pd

# Rutas principales del dataset y de salida
DATASET_DIR = Path("data/raw/student_dermoscopy_segmentation_dataset_v1")
OUT_DIR = Path("data/splits")

# Semilla fija para que todos los miembros del equipo obtengan los mismos splits
SEED = 42

# Objetivos de muestras (sugerencia del profesor: ~150 positivas y ~150 negativas)
TARGET_POS = 150
TARGET_NEG = 150

# Proporciones de división sobre el subconjunto seleccionado
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
# El porcentaje restante (~0.15) se asigna automáticamente a test

# Número de imágenes dentro de train marcadas como lote piloto inicial
N_PILOT = 20

# Columnas exactas en image_level_concept_labels.csv para Globules
GLOBULE_COLS = ["globules__regular", "globules__irregular"]


def load_and_merge_metadata(dataset_dir: Path) -> pd.DataFrame:
    """
    Carga las etiquetas a nivel de imagen y el manifest del estudiante,
    los une por `image_id` y etiqueta cada imagen como:
      - 1 (positiva): al menos una columna de globules vale 1.
      - 0 (negativa): ambas columnas de globules valen explícitamente 0.
    Descarta filas con valores faltantes (NaN) en esas columnas para evitar ambigüedad.
    """
    labels_path = dataset_dir / "metadata" / "image_level_concept_labels.csv"
    manifest_path = dataset_dir / "metadata" / "student_manifest.csv"

    labels_df = pd.read_csv(labels_path)
    manifest_df = pd.read_csv(manifest_path)

    for col in GLOBULE_COLS:
        if col not in labels_df.columns:
            raise ValueError(
                f"Falta la columna '{col}' en image_level_concept_labels.csv. "
                f"Columnas disponibles: {list(labels_df.columns)}"
            )

    if "image_id" not in labels_df.columns or "image_id" not in manifest_df.columns:
        raise ValueError("Falta la columna 'image_id' en labels o en manifest.")

    if "split_group_id" not in manifest_df.columns:
        raise ValueError("Falta la columna 'split_group_id' en student_manifest.csv.")

    df = labels_df.merge(manifest_df, on="image_id", how="inner")
    df = df.drop_duplicates(subset=["image_id"]).reset_index(drop=True)

    is_pos = df[GLOBULE_COLS].eq(1).any(axis=1)
    is_neg = df[GLOBULE_COLS].eq(0).all(axis=1)

    clean_df = df[is_pos | is_neg].copy()
    clean_df["is_positive_globules"] = is_pos.loc[clean_df.index].astype(int)

    total_pos = int((clean_df["is_positive_globules"] == 1).sum())
    total_neg = int((clean_df["is_positive_globules"] == 0).sum())
    print(f"[Dataset completo] Positivos válidos: {total_pos} | Negativos válidos: {total_neg}")

    return clean_df


def select_balanced_groups(
    df: pd.DataFrame,
    target_pos: int,
    target_neg: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Agrupa por `split_group_id` y selecciona aleatoriamente (con semilla fija)
    grupos completos hasta acercarse a `target_pos` imágenes positivas y
    `target_neg` imágenes negativas, sin partir ningún grupo.
    """
    group_summary = (
        df.groupby("split_group_id", dropna=False)
        .agg(
            n_imgs=("image_id", "count"),
            n_pos=("is_positive_globules", "sum"),
        )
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
        f"[Subconjunto seleccionado] Total={len(selected_df)} "
        f"(pos={int((selected_df['is_positive_globules'] == 1).sum())}, "
        f"neg={int((selected_df['is_positive_globules'] == 0).sum())}) "
        f"en {len(selected_gids)} grupos."
    )
    return selected_df


def assign_groups_to_splits(
    selected_df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Asigna cada `split_group_id` completo a `train`, `val` o `test` intentando
    que cada split cumpla su cuota de positivos y negativos (equilibrio de clases
    en los tres conjuntos) y manteniendo grupos enteros en un único split.
    """
    groups = (
        selected_df.groupby("split_group_id", dropna=False)
        .agg(
            n_pos=("is_positive_globules", "sum"),
            n_neg=("is_positive_globules", lambda s: int((s == 0).sum())),
        )
        .reset_index()
    )

    # Ordenar primero los grupos más grandes (para encajarlos bien) con desempate aleatorio
    noise = rng.random(len(groups))
    groups["_score"] = (groups["n_pos"] + groups["n_neg"]) + noise * 0.01
    groups = groups.sort_values("_score", ascending=False).drop(columns=["_score"]).reset_index(drop=True)

    total_pos = int(groups["n_pos"].sum())
    total_neg = int(groups["n_neg"].sum())

    quotas = {
        "train": {
            "pos": total_pos * train_ratio,
            "neg": total_neg * train_ratio,
        },
        "val": {
            "pos": total_pos * val_ratio,
            "neg": total_neg * val_ratio,
        },
        "test": {
            "pos": total_pos * (1.0 - train_ratio - val_ratio),
            "neg": total_neg * (1.0 - train_ratio - val_ratio),
        },
    }

    current = {
        "train": {"pos": 0, "neg": 0},
        "val": {"pos": 0, "neg": 0},
        "test": {"pos": 0, "neg": 0},
    }

    group_to_split = {}

    for _, row in groups.iterrows():
        gid = row["split_group_id"]
        g_pos = int(row["n_pos"])
        g_neg = int(row["n_neg"])

        best_split = None
        best_cost = float("inf")

        # Evaluar qué split queda más cerca de sus cuotas de pos y neg al añadir este grupo
        for s in ["train", "val", "test"]:
            # Si este split ya supera claramente su cuota y otro no, penalizarlo
            def split_deficit(split_name: str, add_p: int, add_n: int) -> float:
                rem_p = quotas[split_name]["pos"] - (current[split_name]["pos"] + add_p)
                rem_n = quotas[split_name]["neg"] - (current[split_name]["neg"] + add_n)
                # Penalizar más pasarse de cuota que quedarse corto
                pen_p = abs(rem_p) if rem_p >= 0 else abs(rem_p) * 1.5
                pen_n = abs(rem_n) if rem_n >= 0 else abs(rem_n) * 1.5
                return pen_p + pen_n

            # Coste total: déficit del split candidato + déficit del resto de splits
            cost = split_deficit(s, g_pos, g_neg)
            for other in ["train", "val", "test"]:
                if other != s:
                    cost += split_deficit(other, 0, 0)

            if cost < best_cost:
                best_cost = cost
                best_split = s

        group_to_split[gid] = best_split
        current[best_split]["pos"] += g_pos
        current[best_split]["neg"] += g_neg

    result_df = selected_df.copy()
    result_df["split"] = result_df["split_group_id"].map(group_to_split)
    return result_df


def mark_pilot_subset(train_df: pd.DataFrame, n_pilot: int) -> pd.DataFrame:
    """
    Marca `n_pilot` imágenes dentro de `train` (`is_pilot = 1`) buscando un reparto
    equilibrado entre positivas y negativas para calibrar criterios en CVAT sin
    perder datos ni tocar `val` o `test`.
    """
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
    """
    Verifica que no exista solape de `image_id` ni de `split_group_id`
    entre ninguno de los pares (`train`, `val`, `test`).
    """
    names = list(split_dfs.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap_imgs = set(split_dfs[a]["image_id"]) & set(split_dfs[b]["image_id"])
            overlap_groups = set(split_dfs[a]["split_group_id"]) & set(split_dfs[b]["split_group_id"])

            if overlap_imgs:
                raise AssertionError(f"Solape de image_id entre {a} y {b}: {overlap_imgs}")
            if overlap_groups:
                raise AssertionError(f"Solape de split_group_id entre {a} y {b}: {overlap_groups}")

    print("[Verificación OK] Cero solape de image_id ni de split_group_id entre train, val y test.")


def main() -> None:
    """Flujo principal: carga, selección equilibrada, división por grupos, piloto y guardado."""
    rng = np.random.default_rng(SEED)
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_df = load_and_merge_metadata(DATASET_DIR)

    selected_df = select_balanced_groups(
        df=clean_df,
        target_pos=TARGET_POS,
        target_neg=TARGET_NEG,
        rng=rng,
    )

    assigned_df = assign_groups_to_splits(
        selected_df=selected_df,
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        rng=rng,
    )

    saved_splits: dict[str, pd.DataFrame] = {}
    for split_name in ["train", "val", "test"]:
        part_df = assigned_df[assigned_df["split"] == split_name].copy()
        part_df = part_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

        if split_name == "train":
            part_df = mark_pilot_subset(part_df, n_pilot=N_PILOT)
            pilot_df = part_df[part_df["is_pilot"] == 1].copy()
            pilot_csv = out_dir / "pilot_from_train.csv"
            pilot_df.to_csv(pilot_csv, index=False)
            print(
                f"[pilot] total={len(pilot_df):2d} "
                f"(pos={int((pilot_df['is_positive_globules'] == 1).sum()):2d}, "
                f"neg={int((pilot_df['is_positive_globules'] == 0).sum()):2d}) -> {pilot_csv}"
            )

        out_csv = out_dir / f"{split_name}.csv"
        part_df.to_csv(out_csv, index=False)
        saved_splits[split_name] = part_df

        n_pos = int((part_df["is_positive_globules"] == 1).sum())
        n_neg = int((part_df["is_positive_globules"] == 0).sum())
        n_groups = int(part_df["split_group_id"].nunique(dropna=False))
        print(
            f"[{split_name:5s}] total={len(part_df):3d} "
            f"(pos={n_pos:3d}, neg={n_neg:3d}) grupos={n_groups:2d} -> {out_csv}"
        )

    verify_no_leakage(saved_splits)


if __name__ == "__main__":
    main()
