from __future__ import annotations

import os

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.join(os.path.dirname(HERE), "data", "BRCA")

SPLITS = ("train", "valid", "test")
M = 3
N = 1
NUM_CLASS = 5
D_ENC = (1000, 1000, 503)
CLASS_NAMES = ("Normal-like", "Basal", "HER2", "LumA", "LumB")

NORMALIZE_MODES = ("minmax", "none")
DEFAULT_NORMALIZE = "minmax"

PROTOCOLS = ("holdout", "full")
DEFAULT_PROTOCOL = "full"

MINMAX_EPS = 1e-10


def _scrub(a: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(a, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def load_brca_csv(
    root: str = DEFAULT_ROOT,
    splits: tuple[str, ...] = ("train", "test"),
) -> dict:

    if not splits or len(set(splits)) != len(splits):
        raise ValueError(f"splits must be a non-empty unique tuple, got {splits}")
    if any(split not in ("train", "test") for split in splits):
        raise ValueError(f"splits must contain only train/test, got {splits}")
    out = {}
    for split, suffix in (("train", "tr"), ("test", "te")):
        if split not in splits:
            continue
        feats = [
            _scrub(np.loadtxt(os.path.join(root, f"{i}_{suffix}.csv"), delimiter=","))
            for i in (1, 2, 3)
        ]
        labels = np.loadtxt(os.path.join(root, f"labels_{suffix}.csv"), delimiter=",")
        out[split] = {"feats": feats, "labels": labels.astype(np.int64)}
    return out


def fit_minmax(feats: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:

    stats = []
    for f in feats:
        lo = f.min(axis=0, keepdims=True)
        hi = (f - lo).max(axis=0, keepdims=True) + MINMAX_EPS
        stats.append((lo.astype(np.float32), hi.astype(np.float32)))
    return stats


def apply_minmax(feats: list[np.ndarray], stats) -> list[np.ndarray]:
    return [((f - lo) / hi).astype(np.float32) for f, (lo, hi) in zip(feats, stats)]


class BRCADataset(Dataset):

    def __init__(self, feats: list[np.ndarray], labels: np.ndarray) -> None:
        if len(feats) != M:
            raise ValueError(f"expected {M} omics, got {len(feats)}")
        n = feats[0].shape[0]
        for m, f in enumerate(feats):
            if f.shape[0] != n:
                raise ValueError(f"omics {m} has n={f.shape[0]}, expected {n}")

        self.x = [torch.from_numpy(np.ascontiguousarray(f, dtype=np.float32)) for f in feats]
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.int64))
        self.token_valid = torch.ones(n, M, N, dtype=torch.bool)
        self.d_enc = tuple(int(f.shape[1]) for f in feats)

        assert self.labels.shape == (n,) and self.labels.dtype == torch.int64
        assert int(self.labels.min()) >= 0 and int(self.labels.max()) < NUM_CLASS

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, i: int):
        return (
            self.x[0][i],
            self.x[1][i],
            self.x[2][i],
            self.token_valid[i],
            self.labels[i],
            i,
        )

    def class_counts(self) -> np.ndarray:
        return np.bincount(self.labels.numpy(), minlength=NUM_CLASS)


def get_brca_loaders(
    root: str = DEFAULT_ROOT,
    protocol: str = DEFAULT_PROTOCOL,
    val_frac: float = 0.15,
    split_seed: int = 0,
    batch_size: int = 612,
    normalize: str = DEFAULT_NORMALIZE,
    with_test: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    train_seed: int | None = None,
) -> dict[str, DataLoader]:

    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}, got {protocol!r}")
    if normalize not in NORMALIZE_MODES:
        raise ValueError(f"normalize must be one of {NORMALIZE_MODES}, got {normalize!r}")
    if protocol == "holdout" and not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")

    raw = load_brca_csv(
        root,
        splits=("train", "test") if with_test else ("train",),
    )
    tr_feats, tr_labels = raw["train"]["feats"], raw["train"]["labels"]
    if with_test:
        te_feats, te_labels = raw["test"]["feats"], raw["test"]["labels"]

    if protocol == "holdout":
        idx_tr, idx_va = train_test_split(
            np.arange(len(tr_labels)),
            test_size=val_frac,
            stratify=tr_labels,
            random_state=split_seed,
        )
        idx_tr = np.sort(idx_tr)
        idx_va = np.sort(idx_va)
    else:
        idx_tr, idx_va = np.arange(len(tr_labels)), None

    fit_feats = [f[idx_tr] for f in tr_feats]

    if normalize == "minmax":
        stats = fit_minmax(fit_feats)
        fit_feats = apply_minmax(fit_feats, stats)
        va_feats = (
            apply_minmax([f[idx_va] for f in tr_feats], stats) if idx_va is not None else None
        )
        if with_test:
            te_feats = apply_minmax(te_feats, stats)
    else:
        va_feats = [f[idx_va] for f in tr_feats] if idx_va is not None else None

    datasets = {"train": BRCADataset(fit_feats, tr_labels[idx_tr])}
    if idx_va is not None:
        datasets["valid"] = BRCADataset(va_feats, tr_labels[idx_va])
    if with_test:
        datasets["test"] = BRCADataset(te_feats, te_labels)

    train_generator = None
    if train_seed is not None:
        train_generator = torch.Generator()
        train_generator.manual_seed(train_seed)

    def _loader(split: str, shuffle: bool) -> DataLoader:
        return DataLoader(
            datasets[split],
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            generator=train_generator if shuffle else None,
        )

    return {s: _loader(s, s == "train") for s in datasets}
