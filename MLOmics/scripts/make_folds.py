#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys

if not __package__:
    from pathlib import Path
    _bundle = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_bundle.parent))
    __package__ = f"{_bundle.name}.MLOmics.scripts"

from ..pcbench import data as pcdata
from ..pcbench.splits import (
    DEFAULT_N_FOLDS,
    DEFAULT_N_REPEATS,
    DEFAULT_SEED,
    make_folds,
    validate_folds,
    write_folds,
)


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False, description="Generate the Pan-cancer folds")
    ap.add_argument("--n-folds", type=int, default=DEFAULT_N_FOLDS)
    ap.add_argument("--n-repeats", type=int, default=DEFAULT_N_REPEATS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=pcdata.DEFAULT_FOLDS_FILE)
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing fold file")
    args = ap.parse_args()

    y = pcdata.load_labels(args.data_dir)
    sample_ids = pcdata.load_sample_ids(args.data_dir)
    print(f"Pan-cancer: {len(sample_ids)} samples, {len(set(y.tolist()))} classes, "
          f"rarest class {min((y == c).sum() for c in set(y.tolist()))}")

    if os.path.exists(args.out) and not args.force:
        print(f"{args.out} already exists; pass --force to overwrite "
              "(this invalidates every result in results/).")
        sys.exit(1)

    folds = make_folds(y, sample_ids, n_folds=args.n_folds,
                       n_repeats=args.n_repeats, seed=args.seed)
    report = validate_folds(folds, y)
    print(json.dumps(report, indent=2, default=str))
    if not report["ok"]:
        print(f"REFUSING to write: some class is absent from a test fold at "
              f"k={args.n_folds}. Lower k.")
        sys.exit(1)

    write_folds(args.out, folds)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
