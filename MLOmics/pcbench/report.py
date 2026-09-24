#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, List, Optional

import pandas as pd

if not __package__:
    from pathlib import Path
    _bundle = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_bundle.parent))
    __package__ = f"{_bundle.name}.MLOmics.pcbench"


def load_results(results_dir: str) -> List[Dict[str, Any]]:
    out = []
    for path in sorted(glob.glob(os.path.join(glob.escape(results_dir), "*.json"))):
        base = os.path.basename(path)
        if base.startswith(("per_class_", "leaderboard")):
            continue
        try:
            with open(path) as fh:
                obj = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"WARNING: skipping unreadable result {path}: "
                  f"{type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        if isinstance(obj, dict):
            obj["_path"] = path
            out.append(obj)
        else:
            print(f"WARNING: skipping {path}: expected a JSON object", file=sys.stderr)
    return out


def _fmt(mean: Optional[float], sd: Optional[float] = None, nd: int = 4) -> str:
    if mean is None:
        return "-"
    if sd is None or sd == 0:
        return f"{mean:.{nd}f}"
    return f"{mean:.{nd}f}+-{sd:.{nd}f}"


def _protocol_short(p: Dict[str, Any]) -> str:
    if p.get("scheme") == "repeated_stratified_kfold":
        s = f'{p.get("n_repeats", "?")}x{p.get("n_folds", "?")}'
        if p.get("complete") is False:
            s += "*"
        return s
    if p.get("scheme") == "whole_cohort_clustering":
        s = f'cohort k-means x{p.get("n_seeds", "?")}'
        if p.get("complete") is False:
            s += "*"
        return s
    if p.get("scheme") == "single_stratified_split":
        return "1 split"
    if p.get("scheme") == "whole_cohort_reference":
        return "reference"
    return str(p.get("scheme", "?"))


def to_row(res: Dict[str, Any]) -> Dict[str, Any]:
    a = res.get("aggregate") or {}
    kind = res.get("baseline_kind", "?")
    if kind == "embedder":
        probe_model = (res.get("probe") or {}).get("model")
        kind = f"embedder+{probe_model}" if probe_model else "embedder+probe"
    rt = res.get("runtime_seconds")
    return {
        "baseline": res.get("baseline", "?"),
        "kind": kind,
        "latent_dim": res.get("latent_dim") if res.get("latent_dim") else "-",
        "protocol_short": _protocol_short(res.get("protocol") or {}),
        "acc": _fmt(a.get("acc_mean"), a.get("acc_sd")),
        "balanced_acc": _fmt(a.get("balanced_acc_mean"), a.get("balanced_acc_sd")),
        "weighted_f1": _fmt(a.get("weighted_f1_mean"), a.get("weighted_f1_sd")),
        "macro_f1": _fmt(a.get("macro_f1_mean"), a.get("macro_f1_sd")),

        "prec": _fmt(a.get("weighted_precision_mean"), a.get("weighted_precision_sd")),
        "nmi": _fmt(a.get("nmi_mean"), a.get("nmi_sd")),
        "ari": _fmt(a.get("ari_mean"), a.get("ari_sd")),
        "runtime": f"{rt/60:.0f}m" if rt else "-",
        "_sort_macro_f1_mean": a.get("macro_f1_mean", float("-inf")),
        "_sort_acc_mean": a.get("acc_mean", float("-inf")),
        "_sort_balanced_acc_mean": a.get("balanced_acc_mean", float("-inf")),
        "_transductive": bool(res.get("transductive", False)),
        "_reference": str(res.get("baseline", "")).startswith("reference:"),
    }


def build_table(results: List[Dict[str, Any]], sort: str = "macro_f1_mean") -> pd.DataFrame:
    rows = [to_row(r) for r in results]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    key = f"_sort_{sort}"
    if key not in df.columns:
        key = "_sort_macro_f1_mean"
    df = df.sort_values(["_reference", "_transductive", key],
                        ascending=[True, True, False]).reset_index(drop=True)
    return df


def main(argv=None):
    from . import data as pcdata

    ap = argparse.ArgumentParser(allow_abbrev=False, description="Export the Pan-cancer leaderboard as CSV")
    ap.add_argument("--results-dir",
                    default=os.path.join(pcdata.repo_root(), "results"))
    ap.add_argument("--sort", default="macro_f1_mean",
                    choices=["macro_f1_mean", "acc_mean", "balanced_acc_mean"])
    ap.add_argument("--out-stem", default=None,
                    help="CSV output path without extension (default: <results_dir>/leaderboard)")
    args = ap.parse_args(argv)

    results = load_results(args.results_dir)
    if not results:
        print(f"No result envelopes in {args.results_dir}. "
              "Run MLOmics/scripts/train_latfuse.sh first.")
        return

    df = build_table(results, sort=args.sort)

    stem = args.out_stem or os.path.join(args.results_dir, "leaderboard")
    public = df.drop(columns=[c for c in df.columns if c.startswith("_")])
    public.to_csv(f"{stem}.csv", index=False)
    print(f"-> {stem}.csv")


if __name__ == "__main__":
    main()
