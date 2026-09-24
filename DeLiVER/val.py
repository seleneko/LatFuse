from __future__ import annotations

import argparse
import sys
from pathlib import Path

if not __package__:
    _bundle = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_bundle.parent))
    __package__ = f"{_bundle.name}.DeLiVER"

import torch
import yaml
from tabulate import tabulate
from torch.utils.data import DataLoader

from .fusion import _paths
from semseg.augmentations_mm import get_val_augmentation
from semseg.datasets import *
from semseg.utils.utils import setup_cudnn

from .fusion.model import LatFuseSegmentation
from .train import evaluate
from .config import stitch_kwargs, validate_config


def main(cfg: dict) -> None:
    validate_config(cfg)
    device = torch.device(cfg["DEVICE"])
    eval_cfg = cfg["EVAL"]
    if eval_cfg.get("MSF", {}).get("ENABLE", False):
        raise NotImplementedError("DeLiVER/val.py only supports single-scale evaluation (MSF is not implemented)")

    transform = get_val_augmentation(eval_cfg["IMAGE_SIZE"])
    dataset = eval(cfg["DATASET"]["NAME"])(
        cfg["DATASET"]["ROOT"], "val", transform, cfg["DATASET"]["MODALS"]
    )
    model = LatFuseSegmentation(
        cfg["MODEL"]["BACKBONE"], dataset.n_classes, cfg["DATASET"]["MODALS"], stitch_kwargs(cfg)
    )
    model_path = str(eval_cfg["MODEL_PATH"])
    if not model_path:
        raise ValueError("EVAL.MODEL_PATH is empty: specify the checkpoint path to evaluate in the configuration")
    state = torch.load(model_path, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    print("Loaded model parameters with strict loading")
    model = model.to(device)

    loader = DataLoader(dataset, batch_size=eval_cfg["BATCH_SIZE"], num_workers=2, pin_memory=False)
    acc, macc, f1, mf1, ious, miou, _ = evaluate(model, loader, device)
    table = {
        "Class": list(dataset.CLASSES) + ["Mean"],
        "IoU": ious + [miou],
        "F1": f1 + [mf1],
        "Acc": acc + [macc],
    }
    print(tabulate(table, headers="keys"))
    print(f"mIoU: {miou}")


def cli() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cfg",
        type=str,
        default=str(Path(__file__).parent / "configs" / "deliver.yaml"),
    )
    args = parser.parse_args()
    with open(args.cfg) as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)
    validate_config(cfg)
    setup_cudnn()
    main(cfg)


if __name__ == "__main__":
    cli()
