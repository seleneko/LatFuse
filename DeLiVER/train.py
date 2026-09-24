from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

if not __package__:
    _bundle = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_bundle.parent))
    __package__ = f"{_bundle.name}.DeLiVER"


from .fusion import _paths

import torch
import yaml
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from semseg.augmentations_mm import get_train_augmentation, get_val_augmentation
from semseg.datasets import *
from semseg.losses import get_loss
from semseg.metrics import Metrics
from semseg.schedulers import get_scheduler
from semseg.utils.utils import fix_seeds, get_logger, print_iou, setup_cudnn

from .fusion.losses import FusionAuxCriterion
from .fusion.model import LatFuseSegmentation
from .fusion.optim import get_optimizer
from .config import stitch_kwargs, validate_config


@torch.no_grad()
def evaluate(model, dataloader, device, loss_fn=None):

    model.eval()
    n_classes = dataloader.dataset.n_classes
    metrics = Metrics(n_classes, dataloader.dataset.ignore_label, device)
    test_loss, iters = 0.0, 0
    for images, labels in tqdm(dataloader, desc="Eval"):
        images = [x.to(device) for x in images]
        labels = labels.to(device)
        preds = model(images)
        metrics.update(preds.softmax(dim=1), labels)
        if loss_fn is not None:
            test_loss += loss_fn(preds, labels).item()
        iters += 1
    test_loss = test_loss / max(iters, 1)
    ious, miou = metrics.compute_iou()
    acc, macc = metrics.compute_pixel_acc()
    f1, mf1 = metrics.compute_f1()
    return acc, macc, f1, mf1, ious, miou, test_loss


def load_target_prior(path: str):
    if not path:
        return None
    obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict) or "target_prior" not in obj:
        raise ValueError("Target prior must contain target_prior; create it with DeLiVER/tools/compute_target_prior.py")
    return obj["target_prior"]


def main(cfg: dict, save_dir: Path, logger) -> None:
    validate_config(cfg)
    start = time.time()
    best_mIoU, best_epoch = 0.0, 0
    num_workers = 2
    device = torch.device(cfg["DEVICE"])
    if device.type == "cuda" and cfg.get("GPU_IDs"):


        device = torch.device(f"cuda:{cfg['GPU_IDs'][0]}")

    train_cfg, eval_cfg = cfg["TRAIN"], cfg["EVAL"]
    dataset_cfg, model_cfg = cfg["DATASET"], cfg["MODEL"]
    loss_cfg, optim_cfg, sched_cfg = cfg["LOSS"], cfg["OPTIMIZER"], cfg["SCHEDULER"]
    aux_cfg = cfg.get("LOSS_AUX", {}) or {}
    epochs, lr = train_cfg["EPOCHS"], optim_cfg["LR"]
    resume_path = str(model_cfg["RESUME"])
    if resume_path and not os.path.isfile(resume_path):
        raise FileNotFoundError(f"MODEL.RESUME does not exist: {resume_path}")
    if train_cfg.get("DDP", False):
        raise NotImplementedError("DeLiVER/train.py only supports single-process DataParallel (DDP is not implemented)")

    traintransform = get_train_augmentation(
        train_cfg["IMAGE_SIZE"], seg_fill=dataset_cfg["IGNORE_LABEL"]
    )
    valtransform = get_val_augmentation(eval_cfg["IMAGE_SIZE"])
    trainset = eval(dataset_cfg["NAME"])(
        dataset_cfg["ROOT"], "train", traintransform, dataset_cfg["MODALS"]
    )
    valset = eval(dataset_cfg["NAME"])(
        dataset_cfg["ROOT"], "val", valtransform, dataset_cfg["MODALS"]
    )
    class_names = trainset.CLASSES

    model = LatFuseSegmentation(
        model_cfg["BACKBONE"], trainset.n_classes, dataset_cfg["MODALS"], stitch_kwargs(cfg)
    )

    resume_ckpt = None
    if resume_path:
        resume_ckpt = torch.load(resume_path, map_location="cpu")
        state = {k.removeprefix("module."): v for k, v in resume_ckpt["model_state_dict"].items()}
        model.load_state_dict(state, strict=True)
        logger.info("Restored model parameters with strict loading")
    else:
        model.init_pretrained(model_cfg["PRETRAINED"])


    criterion = FusionAuxCriterion(
        model.stitch_module,
        ignore_label=dataset_cfg["IGNORE_LABEL"],
        lambda_subset=float(aux_cfg.get("LAMBDA_SUBSET", 0.2)),
        lambda_gate=float(aux_cfg.get("LAMBDA_GATE", 0.0)),
        lambda_decorr=float(aux_cfg.get("LAMBDA_DECORR", 0.0)),
        target_prior=load_target_prior(aux_cfg.get("TARGET_PRIOR", "")),
    ).to(device)

    model = torch.nn.DataParallel(model, device_ids=cfg["GPU_IDs"])
    model = model.to(device)

    iters_per_epoch = len(trainset) // train_cfg["BATCH_SIZE"]
    loss_fn = get_loss(loss_cfg["NAME"], trainset.ignore_label, None)
    optimizer = get_optimizer(model, optim_cfg["NAME"], lr, optim_cfg["WEIGHT_DECAY"])
    scheduler = get_scheduler(
        sched_cfg["NAME"],
        optimizer,
        int((epochs + 1) * iters_per_epoch),
        sched_cfg["POWER"],
        iters_per_epoch * sched_cfg["WARMUP"],
        sched_cfg["WARMUP_RATIO"],
    )
    if resume_ckpt is not None:
        start_epoch = int(resume_ckpt["epoch"])
        optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        best_mIoU = resume_ckpt["best_miou"]
        best_epoch = int(resume_ckpt["epoch"])
    else:
        start_epoch = 0

    trainloader = DataLoader(
        trainset,
        batch_size=train_cfg["BATCH_SIZE"],
        num_workers=num_workers,
        drop_last=True,
        pin_memory=False,
        sampler=RandomSampler(trainset),
    )
    valloader = DataLoader(
        valset, batch_size=eval_cfg["BATCH_SIZE"], num_workers=num_workers, pin_memory=False
    )
    scaler = GradScaler(enabled=train_cfg["AMP"])
    writer = SummaryWriter(str(save_dir))
    logger.info("================== training config =====================")
    logger.info(cfg)
    logger.info("================== parameter count =====================")
    logger.info(sum(p.numel() for p in model.parameters() if p.requires_grad))

    for epoch in range(start_epoch, epochs):
        model.train()
        criterion.train()
        train_loss = 0.0
        lr_now = sum(scheduler.get_lr()) / len(scheduler.get_lr())
        pbar = tqdm(
            enumerate(trainloader),
            total=iters_per_epoch,
            desc=f"Epoch [{epoch + 1}/{epochs}]",
        )
        metrics = Metrics(trainset.n_classes, trainloader.dataset.ignore_label, device)
        last_aux = None
        it = -1

        for it, (sample, lbl) in pbar:
            optimizer.zero_grad(set_to_none=True)
            sample = [x.to(device) for x in sample]
            lbl = lbl.to(device)
            with autocast(enabled=train_cfg["AMP"]):
                logits, aux = model(sample)
                aux_out = criterion(aux, lbl)
                loss = loss_fn(logits, lbl) + aux_out["aux_total"]
                last_aux = aux_out
            metrics.update(logits.softmax(dim=1).detach(), lbl)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            train_loss += loss.item()
            lr_now = sum(scheduler.get_lr()) / len(scheduler.get_lr())
            pbar.set_description(
                f"Epoch [{epoch + 1}/{epochs}] Iter [{it + 1}/{iters_per_epoch}] "
                f"LR {lr_now:.8f} Loss {train_loss / (it + 1):.6f}"
            )

        train_loss /= max(it + 1, 1)
        writer.add_scalar("train/loss", train_loss, epoch)
        if last_aux is not None:
            writer.add_scalar("train/aux_subset", float(last_aux["subset"]), epoch)
            writer.add_scalar("train/aux_gate", float(last_aux["gate"]), epoch)
            writer.add_scalar("train/aux_decorr", float(last_aux["decorr"]), epoch)
        ious, miou = metrics.compute_iou()
        acc, macc = metrics.compute_pixel_acc()
        logger.info(f"Epoch {epoch + 1} train mIoU {miou} loss {train_loss:.6f}")

        if ((epoch + 1) % train_cfg["EVAL_INTERVAL"] == 0 and (epoch + 1) > train_cfg["EVAL_START"]) or (
            epoch + 1
        ) == epochs:
            acc, macc, f1, mf1, ious, miou, test_loss = evaluate(model, valloader, device, loss_fn)
            writer.add_scalar("val/mIoU", miou, epoch)
            logger.info(f"Epoch {epoch + 1} val mIoU {miou} best {max(best_mIoU, miou)}")
            if miou > best_mIoU:
                prev = save_dir / f"latfuse_{model_cfg['BACKBONE']}_{dataset_cfg['NAME']}_epoch{best_epoch}_{best_mIoU}.pth"
                prev_ckp = save_dir / f"latfuse_{model_cfg['BACKBONE']}_{dataset_cfg['NAME']}_epoch{best_epoch}_{best_mIoU}_checkpoint.pth"
                for f in (prev, prev_ckp):
                    if os.path.isfile(f):
                        os.remove(f)
                best_mIoU, best_epoch = miou, epoch + 1
                cur = save_dir / f"latfuse_{model_cfg['BACKBONE']}_{dataset_cfg['NAME']}_epoch{best_epoch}_{best_mIoU}.pth"
                cur_ckp = save_dir / f"latfuse_{model_cfg['BACKBONE']}_{dataset_cfg['NAME']}_epoch{best_epoch}_{best_mIoU}_checkpoint.pth"
                torch.save(model.module.state_dict(), cur)
                torch.save(
                    {
                        "epoch": best_epoch,
                        "model_state_dict": model.module.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "loss": train_loss,
                        "scheduler_state_dict": scheduler.state_dict(),
                        "best_miou": best_mIoU,
                    },
                    cur_ckp,
                )
                logger.info(print_iou(epoch, ious, miou, acc, macc, class_names))

    writer.close()
    end = time.gmtime(time.time() - start)
    logger.info(f"Best mIoU {best_mIoU} @ epoch {best_epoch}; total {time.strftime('%H:%M:%S', end)}")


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

    fix_seeds(3407)
    setup_cudnn()
    save_dir = Path(cfg["SAVE_DIR"])
    resume_path = str(cfg["MODEL"]["RESUME"])
    if resume_path:
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(f"MODEL.RESUME does not exist: {resume_path}")
        save_dir = Path(resume_path).parent
    os.makedirs(save_dir, exist_ok=True)
    logger = get_logger(save_dir / "train.log")
    main(cfg, save_dir, logger)


if __name__ == "__main__":
    cli()
