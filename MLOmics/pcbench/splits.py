from __future__ import annotations

import os
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

DEFAULT_N_FOLDS = 5
DEFAULT_N_REPEATS = 5
DEFAULT_SEED = 42


def make_folds(
    y,
    sample_ids: List[str],
    n_folds: int = DEFAULT_N_FOLDS,
    n_repeats: int = DEFAULT_N_REPEATS,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    y = np.asarray(y)
    if len(y) != len(sample_ids):
        raise ValueError(f"{len(y)} labels vs {len(sample_ids)} sample_ids")
    out = pd.DataFrame({"sample_id": sample_ids})
    for r in range(n_repeats):
        assign = np.empty(len(y), dtype=int)
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed + r)
        for k, (_, test_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
            assign[test_idx] = k
        out[f"repeat_{r}"] = assign
    return out


def validate_folds(folds: pd.DataFrame, y) -> Dict[str, object]:
    y = np.asarray(y)
    cols = [c for c in folds.columns if c.startswith("repeat_")]
    classes = np.unique(y)
    missing: List[Tuple[str, int, int]] = []
    min_support = np.inf
    for col in cols:
        for k in sorted(folds[col].unique()):
            test_y = y[folds[col].values == k]
            present = np.unique(test_y)
            for c in classes:
                if c not in present:
                    missing.append((col, int(k), int(c)))
            counts = np.array([(test_y == c).sum() for c in classes])
            min_support = min(min_support, counts.min())
    return {
        "n_repeats": len(cols),
        "n_folds": int(folds[cols[0]].nunique()),
        "n_classes": int(len(classes)),
        "min_class_support_per_test_fold": int(min_support),
        "missing_class_folds": missing,
        "ok": not missing,
    }


def write_folds(path: str, folds: pd.DataFrame) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    folds.to_csv(path, index=False)
    return path


def load_folds(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Fold file not found: {path}. Generate it with scripts/make_folds.py "
            "and commit it -- baselines must not create their own splits."
        )
    return pd.read_csv(path)


def iter_folds(
    folds: pd.DataFrame,
    sample_ids: Optional[List[str]] = None,
    repeats: Optional[List[int]] = None,
) -> Iterator[Tuple[int, int, np.ndarray, np.ndarray]]:
    if sample_ids is not None:
        if len(sample_ids) != len(set(sample_ids)):
            dupes = sorted({s for s in sample_ids if list(sample_ids).count(s) > 1})
            raise ValueError(
                f"sample_ids contains {len(sample_ids) - len(set(sample_ids))} "
                f"duplicate id(s), e.g. {dupes[:3]}"
            )
        if folds["sample_id"].duplicated().any():
            dupes = folds.loc[folds["sample_id"].duplicated(), "sample_id"].unique()
            raise ValueError(
                f"fold file has {len(dupes)} duplicated sample_id(s), e.g. "
                f"{list(dupes[:3])}"
            )
        if set(sample_ids) != set(folds["sample_id"]):
            missing = set(sample_ids) - set(folds["sample_id"])
            extra = set(folds["sample_id"]) - set(sample_ids)
            raise ValueError(
                "sample_ids do not match the fold file "
                f"({len(sample_ids)} given, {len(folds)} in file; "
                f"{len(missing)} not in the file, {len(extra)} not in the cohort)"
            )
        folds = folds.set_index("sample_id").loc[sample_ids].reset_index()
    cols = [c for c in folds.columns if c.startswith("repeat_")]
    if repeats is not None:
        unknown = [r for r in repeats if f"repeat_{r}" not in cols]
        if unknown:
            raise ValueError(
                f"fold file has no repeat(s) {unknown} "
                f"(available: {[int(c.split('_')[1]) for c in cols]})"
            )
        cols = [f"repeat_{r}" for r in repeats]
    for col in cols:
        r = int(col.split("_")[1])
        assign = folds[col].values
        for k in sorted(np.unique(assign)):
            test_idx = np.where(assign == k)[0]
            train_idx = np.where(assign != k)[0]
            yield r, int(k), train_idx, test_idx


def fold_seed(repeat: int, fold: int, seed_base: int = DEFAULT_SEED) -> int:
    return seed_base + 1000 * repeat + fold
