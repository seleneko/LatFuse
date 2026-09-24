from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from . import data as pcdata
from .evaluation import (
    build_result, fold_metrics, score_folds, slug, write_oof_rows, write_result,
)
from .splits import DEFAULT_SEED, load_folds


_REPO = pcdata.repo_root()


def repo_root() -> str:
    return _REPO


def file_sha256(path: str) -> str:

    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_common_args(ap: argparse.ArgumentParser, *, default_epochs: int,
                    baseline_name: str | None = None) -> None:
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--folds-file", default=None)
    ap.add_argument("--output-dir", default=os.path.join(_REPO, "results"))
    ap.add_argument("--omics", default=None,
                    help="comma-separated subset, e.g. miRNA (default: all four). "
                         "The model's view count follows this list.")
    ap.add_argument("--repeat", type=int, default=0,
                    help="first repeat column of the committed fold file to use")
    ap.add_argument("--repeats", type=int, default=None,
                    help="how many consecutive repeats to run (default: all)")
    ap.add_argument("--folds", type=int, default=None,
                    help="how many folds per repeat (default: all)")
    ap.add_argument("--epochs", type=int, default=default_epochs)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--seed-base", type=int, default=None,
                    help="re-base the model seed; the splits never move, so runs "
                         "differing only here differ only in model randomness")
    if baseline_name is None:
        ap.add_argument("--baseline", default=None,
                        help="name recorded in the result (default: the model name)")
    else:
        ap.set_defaults(baseline=baseline_name)


def resolve_device(name: str):
    import torch
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(seed: int) -> None:

    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def class_prior_sample_weight(labels: np.ndarray, num_class: int) -> np.ndarray:
    counts = np.zeros(num_class)
    for c in range(num_class):
        counts[c] = np.sum(labels == c)
    weights = np.zeros(labels.shape)
    for c in range(num_class):
        weights[np.where(labels == c)[0]] = counts[c] / np.sum(counts)
    return weights


def load_cohort(args):

    omics_types = args.omics.split(",") if args.omics else None
    arrays, y, sample_ids = pcdata.load_omics_arrays(omics_types, args.data_dir)
    names = pcdata.canonical_omics(list(arrays))
    return [arrays[n] for n in names], names, y, sample_ids


def folds_to_run(args, sample_ids) -> List:


    if args.repeats is not None and args.repeats < 1:
        raise SystemExit(f"--repeats must be >= 1, got {args.repeats}")
    if args.folds is not None and args.folds < 1:
        raise SystemExit(f"--folds must be >= 1, got {args.folds}")

    folds_path = pcdata.folds_file(args.folds_file)
    folds_df = load_folds(folds_path)
    available = sorted(int(c.split("_")[1]) for c in folds_df.columns
                       if c.startswith("repeat_"))
    n_repeats = len(available) if args.repeats is None else args.repeats
    repeats = list(range(args.repeat, args.repeat + n_repeats))
    unknown = [r for r in repeats if r not in available]
    if unknown:
        raise SystemExit(f"{folds_path} has no repeat(s) {unknown} (available: {available})")

    n_folds_full = int(folds_df[f"repeat_{repeats[0]}"].max()) + 1
    keep = n_folds_full if args.folds is None else args.folds
    splits = [(r, k, tr, te)
              for r, k, tr, te in pcdata.load_splits(sample_ids, repeats=repeats,
                                                     path=folds_path)
              if k < keep]
    if not splits:
        raise SystemExit(
            f"no fold to run: repeats={repeats}, folds<{keep} selected nothing "
            f"from {folds_path}")
    return splits, n_folds_full, len(available), folds_path


def minmax_train_fit(Xtr: np.ndarray, Xte: np.ndarray, eps: float = 1e-10):

    lo = np.min(Xtr, axis=0, keepdims=True)
    Xtr = Xtr - lo
    Xte = Xte - lo
    hi = np.max(Xtr, axis=0, keepdims=True) + eps
    return Xtr / hi, Xte / hi


class ResultWriter:


    def __init__(self, args, *, baseline: str, splits, n_folds_full: int,
                 n_repeats_full: int, folds_path: str, view_names: Sequence[str],
                 extra: Optional[Dict[str, Any]] = None,
                 fitted_on: str = "train"):
        self.args = args
        self.fitted_on = fitted_on
        self.baseline = args.baseline or baseline
        self.splits = list(splits)
        self.repeats = sorted({r for r, _, _, _ in self.splits})
        self.n_folds = len({k for _, k, _, _ in self.splits})
        self.n_folds_full = n_folds_full
        self.full_protocol = n_folds_full * n_repeats_full
        self.folds_path = folds_path
        self.view_names = list(view_names)
        self.extra = dict(extra or {})
        self.seed_base = DEFAULT_SEED if args.seed_base is None else args.seed_base
        self.per_fold: List[Dict[str, Any]] = []
        self.oof_true: List[np.ndarray] = []
        self.oof_pred: List[np.ndarray] = []
        self.oof_rows: List[Dict[str, Any]] = []
        self.t0 = time.time()
        self.runtime_seconds_override: Optional[float] = None
        self.folds_sha256 = file_sha256(self.folds_path)
        os.makedirs(args.output_dir, exist_ok=True)

    def add(
        self,
        y_true,
        y_pred,
        repeat: int,
        fold: int,
        *,
        fold_extra: Optional[Mapping[str, Any]] = None,
        sample_ids: Optional[Sequence[str]] = None,
        row_extra: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        y_true = np.asarray(y_true).reshape(-1)
        y_pred = np.asarray(y_pred).reshape(-1)
        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"y_true/y_pred shape mismatch: {y_true.shape} vs {y_pred.shape}"
            )
        m = dict(fold_extra or {})
        m.update(fold_metrics(y_true, y_pred, repeat, fold))
        self.per_fold.append(m)
        self.oof_true.append(y_true)
        self.oof_pred.append(y_pred)

        if row_extra and sample_ids is None:
            raise ValueError("row_extra requires sample_ids")
        if sample_ids is not None:
            ids = [str(sample_id) for sample_id in sample_ids]
            if len(ids) != len(y_true):
                raise ValueError(
                    f"{len(ids)} sample_ids for {len(y_true)} OOF predictions"
                )
            columns: Dict[str, List[Any]] = {}
            for key, value in dict(row_extra or {}).items():
                if isinstance(value, str) or np.isscalar(value):
                    columns[key] = [value] * len(ids)
                else:
                    values = list(value)
                    if len(values) != len(ids):
                        raise ValueError(
                            f"OOF column {key!r} has {len(values)} values for "
                            f"{len(ids)} samples"
                        )
                    columns[key] = values
            for row, sample_id in enumerate(ids):
                record: Dict[str, Any] = {}
                for key, values in columns.items():
                    value = values[row]
                    record[key] = value.item() if isinstance(value, np.generic) else value
                record.update({
                    "repeat": int(repeat),
                    "fold": int(fold),
                    "sample_id": sample_id,
                    "y_true": y_true[row].item(),
                    "y_pred": y_pred[row].item(),
                })
                self.oof_rows.append(record)

        print(f'  r{repeat} f{fold}  ACC={m["acc"]:.4f} BA={m["balanced_acc"]:.4f} '
              f'mF1={m["macro_f1"]:.4f} PREC={m["weighted_precision"]:.4f} '
              f'NMI={m["nmi"]:.4f} ARI={m["ari"]:.4f}  [{len(self.per_fold)}/{len(self.splits)}]',
              flush=True)
        self.dump()
        return m

    def _protocol(self) -> Dict[str, Any]:
        done = len(self.per_fold)
        protocol = {
            "scheme": "repeated_stratified_kfold",
            "n_folds": self.n_folds,
            "n_repeats": len(self.repeats),
            "folds_file_sha256": self.folds_sha256,
            "repeats": self.repeats,
            "folds_file": os.path.relpath(self.folds_path, _REPO),
            "folds_completed": done,
            "folds_planned": len(self.splits),
            "folds_in_full_protocol": self.full_protocol,
            "complete": done == self.full_protocol,
        }
        if self.oof_rows:
            protocol["oof_predictions"] = os.path.relpath(
                os.path.join(self.args.output_dir, f"oof_{slug(self.baseline)}.csv"),
                _REPO,
            )
        return protocol

    def dump(self) -> Optional[Dict[str, Any]]:
        if not self.per_fold:
            return None


        model_config = {
            k: v for k, v in self.extra.items()
            if k not in {"device"}
        }
        model_config["epochs"] = self.args.epochs
        runtime_seconds = (
            self.runtime_seconds_override
            if self.runtime_seconds_override is not None
            else time.time() - self.t0
        )
        result = build_result(
            baseline=self.baseline,
            scored=score_folds(self.per_fold, self.oof_true, self.oof_pred),
            protocol=self._protocol(),
            baseline_kind="predictor",
            fitted_on=self.fitted_on,
            runtime_seconds=runtime_seconds,
            omics=self.view_names,
            n_views=len(self.view_names),
            epochs=self.args.epochs,
            seed_base=self.seed_base,
            model_config=model_config,
            **self.extra,
        )
        write_result(result, self.args.output_dir)
        if self.oof_rows:
            write_oof_rows(self.oof_rows, self.args.output_dir, self.baseline)
        return result

    def finish(self) -> Optional[Dict[str, Any]]:
        result = self.dump()
        if not result:
            print("no fold completed; nothing written")
            return None
        a = result["aggregate"]
        print(f'\n{self.baseline}  views={len(self.view_names)}  '
              f'folds={len(self.per_fold)}/{self.full_protocol}  '
              f'ACC={a["acc_mean"]:.4f}+-{a["acc_sd"]:.4f}  '
              f'BA={a["balanced_acc_mean"]:.4f}  '
              f'mF1={a["macro_f1_mean"]:.4f}+-{a["macro_f1_sd"]:.4f}')


        print(f'  PREC={a["weighted_precision_mean"]:.4f}  NMI={a["nmi_mean"]:.4f}  '
              f'ARI={a["ari_mean"]:.4f}')
        if not result["protocol"]["complete"]:
            print(f'  NOTE: incomplete protocol -- '
                  f'{len(self.per_fold)}/{self.full_protocol} folds of the full protocol')
        print(f'  -> {os.path.join(self.args.output_dir, self.baseline)}.json')
        return result
