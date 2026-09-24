from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .splits import iter_folds, load_folds

DATASET = "Pan-cancer"
VERSION = "Original"
OMICS_TYPES = ["mRNA", "miRNA", "CNV", "Methy"]

N_SAMPLES = 8314
N_CLASSES = 32
N_FEATURES = {"mRNA": 3217, "miRNA": 383, "CNV": 3105, "Methy": 3139}

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(_REPO_ROOT, "data", DATASET)
DEFAULT_FOLDS_FILE = os.path.join(_REPO_ROOT, "splits", f"{DATASET}_folds.csv")


def repo_root() -> str:
    return _REPO_ROOT


def _resolve(data_dir: Optional[str]) -> str:
    d = data_dir or os.environ.get("PCBENCH_DATA_DIR") or DEFAULT_DATA_DIR
    if not os.path.isdir(d):
        raise FileNotFoundError(
            f"Pan-cancer data directory not found: {d}\n"
            "Run ./download.sh, or pass --data-dir / set PCBENCH_DATA_DIR."
        )
    if not os.path.exists(os.path.join(d, f"{DATASET}_mRNA.csv")):
        nested = os.path.join(d, DATASET)
        if os.path.exists(os.path.join(nested, f"{DATASET}_mRNA.csv")):
            return nested
        raise FileNotFoundError(f"{DATASET}_mRNA.csv not found under {d}")
    return d


def canonical_omics(omics_types: Optional[Sequence[str]] = None) -> List[str]:
    if not omics_types:
        return list(OMICS_TYPES)
    requested = [str(n).strip() for n in omics_types if str(n).strip()]
    if not requested:
        raise ValueError("omics selection is empty")
    unknown = [n for n in requested if n not in OMICS_TYPES]
    if unknown:
        raise ValueError(f"unknown omics {unknown}; expected a subset of {OMICS_TYPES}")
    dupes = sorted({n for n in requested if requested.count(n) > 1})
    if dupes:
        raise ValueError(f"omics requested more than once: {dupes}")
    return [n for n in OMICS_TYPES if n in set(requested)]


def load_omics(
    omics_types: Optional[Sequence[str]] = None,
    data_dir: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    d = _resolve(data_dir)
    names = canonical_omics(omics_types)
    out: Dict[str, pd.DataFrame] = {}
    for name in names:
        path = os.path.join(d, f"{DATASET}_{name}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Omics file not found: {path}")
        out[name] = pd.read_csv(path, index_col=0, low_memory=False)
    return out


def load_labels(data_dir: Optional[str] = None) -> np.ndarray:
    d = _resolve(data_dir)
    path = os.path.join(d, f"{DATASET}_label_num.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Label file not found: {path}")
    return pd.read_csv(path).iloc[:, 0].values.astype(int)


def load_sample_ids(data_dir: Optional[str] = None) -> List[str]:
    d = _resolve(data_dir)
    path = os.path.join(d, f"{DATASET}_mRNA.csv")
    return pd.read_csv(path, index_col=0, nrows=0).columns.tolist()


def check_alignment(omics: Dict[str, pd.DataFrame], labels: np.ndarray) -> List[str]:
    names = list(omics)
    ref = list(omics[names[0]].columns)
    for name in names[1:]:
        if list(omics[name].columns) != ref:
            raise ValueError(
                f"sample column order of {name!r} differs from {names[0]!r}; "
                "concatenating would pair different patients across omics"
            )
    if len(labels) != len(ref):
        raise ValueError(
            f"{len(labels)} labels vs {len(ref)} samples -- the label file aligns "
            "by position, so a mismatch mislabels the whole cohort"
        )
    return ref


def load_omics_arrays(
    omics_types: Optional[Sequence[str]] = None,
    data_dir: Optional[str] = None,
    dtype: str = "float32",
):
    omics = load_omics(omics_types, data_dir)
    y = load_labels(data_dir)
    sample_ids = check_alignment(omics, y)
    arrays = {k: df.T.values.astype(dtype) for k, df in omics.items()}
    return arrays, y, sample_ids


def folds_file(path: Optional[str] = None) -> str:
    return path or os.environ.get("PCBENCH_FOLDS_FILE") or DEFAULT_FOLDS_FILE


def load_splits(
    sample_ids: Sequence[str],
    repeats: Optional[Sequence[int]] = None,
    path: Optional[str] = None,
):
    folds = load_folds(folds_file(path))
    return list(
        iter_folds(folds, sample_ids=list(sample_ids),
                   repeats=list(repeats) if repeats is not None else None)
    )


def describe(data_dir: Optional[str] = None) -> Dict[str, object]:
    y = load_labels(data_dir)
    sample_ids = load_sample_ids(data_dir)
    labels, counts = np.unique(y, return_counts=True)
    return {
        "dataset": DATASET,
        "version": VERSION,
        "n_samples": len(sample_ids),
        "n_classes": int(len(labels)),
        "class_counts": {int(c): int(n) for c, n in zip(labels, counts)},
        "rarest_class_size": int(counts.min()),
        "largest_class_size": int(counts.max()),
        "imbalance_ratio": float(counts.max() / counts.min()),
        "majority_class_fraction": float(counts.max() / counts.sum()),
    }
