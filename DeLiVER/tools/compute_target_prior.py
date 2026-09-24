from __future__ import annotations

import argparse
import sys
from pathlib import Path

if not __package__:
    _bundle = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_bundle.parent))
    __package__ = f"{_bundle.name}.DeLiVER.tools"

import torch
import yaml
from tqdm import tqdm

from ..fusion import _paths
from semseg.datasets import *
from ..config import validate_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, required=True)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--out", type=str, default="target_prior.pt")
    args = parser.parse_args()

    with open(args.cfg) as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)
    validate_config(cfg, require_target_prior=False)
    dcfg = cfg["DATASET"]
    ignore = int(dcfg["IGNORE_LABEL"])

    dataset = eval(dcfg["NAME"])(dcfg["ROOT"], args.split, None, dcfg["MODALS"])
    if dcfg["NAME"] == "MCubeS":


        print("Warning: MCubeS statistics reflect sampling frequencies from the internal cropping pipeline, not full-image frequencies; --split val is recommended.")
    n_classes = dataset.n_classes
    counts = torch.zeros(n_classes, dtype=torch.long)

    for i in tqdm(range(len(dataset)), desc=f"count {dcfg['NAME']}/{args.split}"):
        _, lbl = dataset[i]
        v = lbl.reshape(-1).long()
        v = v[v != ignore]
        if v.numel():

            counts += torch.bincount(v, minlength=n_classes)[:n_classes]

    total = int(counts.sum())
    pi = (counts + 1).double() / (total + n_classes)
    out = {"target_prior": pi.log().float(), "counts": counts}
    torch.save(out, args.out)
    print(f"classes={n_classes} valid_pixels={total}")
    print(f"target_prior saved to {args.out}")


if __name__ == "__main__":
    main()
