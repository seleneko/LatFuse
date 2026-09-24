from __future__ import annotations


if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _project_root = _Path(__file__).resolve().parents[1]
    _sys.path.insert(0, str(_project_root.parent))
    __package__ = f"{_project_root.name}.MOSI"

import argparse
import json
import pickle
import warnings
from pathlib import Path

from ..utils import sha256_file
from .dataloader import SPLITS, split_pickle_path


def prepare_splits(source: Path) -> dict[str, str]:
    if not source.is_file():
        raise FileNotFoundError(source)
    targets = {split: split_pickle_path(source, split) for split in SPLITS}
    existing = [str(path) for path in targets.values() if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite existing isolated MOSI splits: "
            + ", ".join(existing)
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with source.open("rb") as handle:
            raw = pickle.load(handle)
    if not isinstance(raw, dict):
        raise ValueError("MOSI monolithic pickle must contain a split dictionary")
    missing = [split for split in SPLITS if split not in raw]
    if missing:
        raise ValueError(f"MOSI monolithic pickle is missing splits: {missing}")

    staged: list[tuple[Path, Path]] = []
    try:
        for split, target in targets.items():
            temporary = target.with_suffix(target.suffix + ".tmp")
            if temporary.exists():
                raise FileExistsError(f"stale split staging file exists: {temporary}")
            staged.append((temporary, target))
            with temporary.open("xb") as handle:
                pickle.dump(raw[split], handle, protocol=pickle.HIGHEST_PROTOCOL)
        for temporary, target in staged:
            temporary.replace(target)
    except Exception:
        for temporary, _ in staged:
            if temporary.exists():
                temporary.unlink()
        raise

    return {str(path): sha256_file(path) for path in targets.values()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a MOSI split dictionary into "
            "independently readable train/valid/test sidecars."
        ),
        allow_abbrev=False,
    )
    parser.add_argument("--source", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    hashes = prepare_splits(args.source)
    print(
        json.dumps(
            {
                "source": str(args.source),
                "sidecar_sha256": hashes,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
