from __future__ import annotations


if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _project_root = _Path(__file__).resolve().parents[1]
    _sys.path.insert(0, str(_project_root.parent))
    __package__ = f"{_project_root.name}.MOSI"

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from dataclasses import asdict

import numpy as np
import torch
from ..utils import sha256_file
from ..model import FusionConfig
from ..model.losses import (
    l1_per_sample,
    lattice_losses,
    validate_objective_config,
)
from .dataloader import (
    AV_MASK_MODES,
    DEFAULT_AV_MASK,
    DEFAULT_PKL,
    split_pickle_path,
    get_mosi_loaders,
)
from .metrics import HIGHER_IS_BETTER, eval_mosi_regression, format_metrics
from .model import MosiModel


def requested_splits(search_mode: bool) -> tuple[str, ...]:
    return ("train", "valid") if search_mode else ("train", "valid", "test")


def build_param_groups(model, lr, l2, bert_lr, bert_l2):

    extra_no_decay = model.fuser.no_weight_decay_ids()

    def no_decay(name, p):
        return p.ndim <= 1 or id(p) in extra_no_decay

    groups = {"bd": [], "bn": [], "hd": [], "hn": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = ("b" if name.startswith("bert.") else "h") + ("n" if no_decay(name, p) else "d")
        groups[key].append(p)

    spec = [("bd", bert_lr, bert_l2), ("bn", bert_lr, 0.0), ("hd", lr, l2), ("hn", lr, 0.0)]
    return [
        {"params": groups[k], "lr": g_lr, "weight_decay": g_wd, "name": k}
        for k, g_lr, g_wd in spec
        if groups[k]
    ]


def _cosine_lr_lambda(warmup_steps, anneal_steps):
    def fn(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        if step >= anneal_steps:
            return 0.0
        progress = (step - warmup_steps) / max(1, anneal_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return fn


def _ccc(pred, label, eps=1e-8):
    pm, lm = pred.mean(), label.mean()
    pv = ((pred - pm) ** 2).mean()
    lv = ((label - lm) ** 2).mean()
    cov = ((pred - pm) * (label - lm)).mean()
    return 2.0 * cov / (pv + lv + (pm - lm) ** 2 + eps)


def _pairwise_rank(pred, label):
    dt = label.unsqueeze(1) - label.unsqueeze(0)
    dp = pred.unsqueeze(1) - pred.unsqueeze(0)
    mask = (dt > 0).to(pred.dtype)
    hinge = torch.relu(dt - dp) * mask
    return hinge.sum() / mask.sum().clamp(min=1.0)


def compute_loss(pred, label, label_weight_alpha=0.0, ccc_weight=0.0, lambda_rank=0.0):
    err = torch.abs(pred - label)
    if label_weight_alpha > 0:
        w = 1.0 + label_weight_alpha * torch.abs(label)
        base = (w * err).sum() / w.sum()
    else:
        base = err.mean()
    if ccc_weight > 0:
        loss = (1.0 - ccc_weight) * base + ccc_weight * (1.0 - _ccc(pred, label))
    else:
        loss = base
    if lambda_rank > 0:
        loss = loss + lambda_rank * _pairwise_rank(pred, label)
    return loss


def run_epoch(
    model,
    loader,
    optimizer,
    train: bool,
    cuda: bool,
    grad_clip: float = 0.0,
    scheduler=None,
    use_bert: bool = False,
    label_weight_alpha: float = 0.0,
    ccc_weight: float = 0.0,
    lambda_rank: float = 0.0,
    lambda_subset: float = 0.0,
    lambda_gate: float = 0.0,
    lambda_decorr: float = 0.0,
    target_prior: float | None = None,
    gate_eps: float = 1e-6,
    decorr_eps: float = 1e-6,
) -> dict:
    model.train() if train else model.eval()

    preds_all, truth_all = [], []
    subset_sum = gate_loss_sum = decorr_sum = 0.0
    lat_nb = 0
    n_seen = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for text, text_bert, audio, vision, mask, label, _ids in loader:
            if cuda:
                text, audio, vision = text.cuda(), audio.cuda(), vision.cuda()
                mask, label = mask.cuda(), label.cuda()
                if use_bert:
                    text_bert = text_bert.cuda()
            if train:
                optimizer.zero_grad()

            out = model(text, audio, vision, mask, text_bert=text_bert if use_bert else None)
            pred = out.pred
            loss = compute_loss(pred, label, label_weight_alpha, ccc_weight, lambda_rank)

            lat = lattice_losses(
                out.fusion,
                label,
                l1_per_sample,
                lambda_subset=lambda_subset,
                lambda_gate=lambda_gate,
                lambda_decorr=lambda_decorr,
                target_prior=target_prior,
                gate_eps=gate_eps,
                decorr_eps=decorr_eps,
                train=train,
            )
            if train:
                if lambda_subset > 0:
                    loss = loss + lambda_subset * lat.subset
                if lambda_gate > 0:
                    loss = loss + lambda_gate * lat.gate
                if lambda_decorr > 0:
                    loss = loss + lambda_decorr * lat.decorr
            bs = int(label.shape[0])
            subset_sum += float(lat.subset.item()) * bs
            gate_loss_sum += float(lat.gate.item())
            decorr_sum += float(lat.decorr.item()) * bs
            n_seen += bs
            lat_nb += 1

            if train:
                loss.backward()
                if grad_clip > 0:
                    if use_bert:

                        torch.nn.utils.clip_grad_norm_(model.bert.parameters(), grad_clip)
                        head = [p for n, p in model.named_parameters() if not n.startswith("bert.")]
                        torch.nn.utils.clip_grad_norm_(head, grad_clip)
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            preds_all.append(pred.detach().cpu())
            truth_all.append(label.detach().cpu())

    metrics = eval_mosi_regression(torch.cat(preds_all), torch.cat(truth_all))
    n = max(n_seen, 1)
    metrics["subset"] = subset_sum / n
    metrics["gate"] = gate_loss_sum / max(lat_nb, 1)
    metrics["decorr"] = decorr_sum / n
    return metrics


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--no-cuda", action="store_true", default=False)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--l2", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8, help="early-stop patience on val MAE")
    p.add_argument("--grad-clip", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-path", type=str, default=DEFAULT_PKL)
    p.add_argument(
        "--search-mode",
        action="store_true",
        default=False,
        help="instantiate and evaluate train/valid datasets only; never construct "
        "or forward a test dataset",
    )

    p.add_argument("--d-x", type=int, default=256, help="context width d_x")
    p.add_argument("--heads", type=int, default=8, help="H: attention heads")
    p.add_argument(
        "--audio-dim",
        type=int,
        default=5,
        help="audio feature dim per token in the data pkl (5=COVAREP default, 768=HuBERT/WavLM/Data2Vec-Base)",
    )

    p.add_argument(
        "--label-weight-alpha",
        type=float,
        default=0.0,
        help="weight the per-sample L1 by (1+alpha*|label|), normalized; 0 = plain L1",
    )
    p.add_argument(
        "--ccc-weight",
        type=float,
        default=0.0,
        help="blend weight w on (1-CCC): loss=(1-w)*base+w*(1-CCC); 0 = base only",
    )
    p.add_argument(
        "--lambda-rank",
        type=float,
        default=0.0,
        help="weight on the gap-proportional pairwise ranking hinge relu((y_i-y_j)-(p_i-p_j)); 0 disables",
    )

    p.add_argument(
        "--use-bert",
        action="store_true",
        default=False,
        help="train a BERT text encoder on text_bert ids instead of frozen 768-d features",
    )
    p.add_argument("--bert-lr", type=float, default=2e-5)
    p.add_argument("--bert-l2", type=float, default=1e-2)
    p.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.06,
        help="cosine-warmup fraction of total steps (BERT mode only)",
    )
    p.add_argument(
        "--bert-anneal-epochs",
        type=int,
        default=None,
        help="epoch at which the BERT-group cosine LR reaches 0 (default: --epochs)",
    )
    p.add_argument(
        "--head-anneal-epochs",
        type=int,
        default=None,
        help="epoch at which the head-group cosine LR reaches 0 (default: --epochs)",
    )
    p.add_argument(
        "--freeze-bert-epochs",
        type=int,
        default=0,
        help="keep BERT frozen for the first N epochs, then unfreeze",
    )
    p.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="human label for the run dir; default 'mosi-bert'/'mosi'",
    )
    p.add_argument(
        "--runs-root",
        type=str,
        default=None,
        help="root dir for run folders; default <project>/runs",
    )
    p.add_argument(
        "--no-save-ckpt",
        dest="save_ckpt",
        action="store_false",
        default=True,
        help="do not save the best-val checkpoint",
    )

    p.add_argument(
        "--av-mask",
        type=str,
        default=DEFAULT_AV_MASK,
        choices=AV_MASK_MODES,
        help="audio/vision validity rows: use each modality's nonzero frames by default, "
        "or copy the BERT attention row with 'text'",
    )

    p.add_argument(
        "--lambda-subset",
        type=float,
        default=0.2,
        help="weight on the order-balanced subset supervision",
    )
    p.add_argument(
        "--lambda-gate",
        type=float,
        default=0.0,
        help="weight on the native edge-gate calibration loss",
    )
    p.add_argument(
        "--gate-eps",
        type=float,
        default=1e-6,
        help="epsilon in the predictability ratio and the gate-loss normaliser",
    )
    p.add_argument(
        "--lambda-decorr",
        type=float,
        default=0.0,
        help="weight on the Moebius-component decorrelation",
    )
    p.add_argument(
        "--decorr-eps", type=float, default=1e-6, help="epsilon in the decorrelation normaliser"
    )

    p.add_argument("--refiner-steps", type=int, default=2, help="T refinement steps inside Phi")
    p.add_argument("--tower-layers", type=int, default=1, help="context tower depth")
    p.add_argument("--d-h", type=int, default=None, help="subset width d_h (default: --d-x)")
    p.add_argument("--d-u", type=int, default=None, help="readout width d (default: d_h)")
    p.add_argument(
        "--neighbourhood",
        type=str,
        default="point",
        choices=("point", "band", "global"),
        help="cross-attention source neighbourhood inside Phi",
    )
    p.add_argument(
        "--band-radius", type=int, default=2, help="band radius w (only for --neighbourhood band)"
    )

    p.add_argument("--pi-z-kind", type=str, default="sinusoidal", choices=("sinusoidal", "none"))
    p.add_argument("--mu-kind", type=str, default="learned", choices=("learned", "sinusoidal"))
    p.add_argument(
        "--pos-gate",
        type=float,
        nargs=3,
        default=[1.0, 1.0, 1.0],
        metavar=("TEXT", "AUDIO", "VISION"),
        help="per-modality gate on pi_x; (0 1 1) switches it off for the text row",
    )
    p.add_argument(
        "--input-layernorm", action="store_true", default=False, help="LayerNorm e_m before W_enc"
    )
    p.add_argument(
        "--pretask-norm",
        action="store_true",
        default=False,
        help="LayerNorm the pooled c_M before W_task",
    )
    p.add_argument("--drop-tower-attn", type=float, default=0.0)
    p.add_argument("--drop-tower-ffn", type=float, default=0.0)
    p.add_argument("--kv-layernorm", action="store_true", default=False,
                   help="normalize context keys and values before projection")
    return p


def parse_args(argv=None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def validate_flags(args) -> None:
    validate_objective_config(lambda_subset=args.lambda_subset, lambda_gate=args.lambda_gate,
                              lambda_decorr=args.lambda_decorr, ccc_weight=args.ccc_weight,
                              lambda_rank=args.lambda_rank)
    if args.epochs < 1:
        raise ValueError("epochs must be >= 1")
    if args.gate_eps < 0 or args.decorr_eps < 0:
        raise ValueError("gate_eps and decorr_eps must be >= 0")


class _Tee:

    def __init__(self, *streams):
        self._streams = streams

    def write(self, s):
        for st in self._streams:
            st.write(s)

    def flush(self):
        for st in self._streams:
            st.flush()

    def isatty(self):
        return getattr(self._streams[0], "isatty", lambda: False)()

    def __getattr__(self, name):

        return getattr(self._streams[0], name)


def setup_run_dir(args) -> Path:
    root = (
        Path(args.runs_root) if args.runs_root else Path(__file__).resolve().parent.parent / "runs"
    )
    if args.run_name:
        name = args.run_name
    else:
        name = "mosi-bert" if args.use_bert else "mosi"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = root / f"{stamp}_{name}_seed{args.seed}"
    suffix = 1
    while run_dir.exists():
        run_dir = root / f"{stamp}-{suffix}_{name}_seed{args.seed}"
        suffix += 1
    (run_dir / "ckpt").mkdir(parents=True, exist_ok=False)
    with open(run_dir / "args.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    return run_dir


def build_fusion_config(args) -> FusionConfig:
    return FusionConfig(
        d_enc=[768, args.audio_dim, 20], M=3, d_x=args.d_x,
        d_h=args.d_h if args.d_h is not None else args.d_x, H=args.heads,
        tower={"kind": "transformer", "L_m": args.tower_layers,
               "attn_dropout": args.drop_tower_attn, "ffn_dropout": args.drop_tower_ffn},
        embed={"pi_z_kind": args.pi_z_kind, "mu_kind": args.mu_kind,
               "pos_gate": tuple(args.pos_gate)},
        refiner={"T": args.refiner_steps, "neighbourhood": args.neighbourhood,
                 "band_radius": args.band_radius, "kv_layernorm": args.kv_layernorm},
        readout={"d_u": args.d_u, "pretask_norm": args.pretask_norm},
        context={"input_layernorm": args.input_layernorm},
        head={"task_mode": "global", "d_out": 1},
    )


def build_model(args) -> MosiModel:
    return MosiModel(config=build_fusion_config(args), use_bert=args.use_bert)


def main() -> int:
    args = parse_args()
    args.data_path = str(Path(args.data_path).resolve())
    try:
        validate_flags(args)
    except ValueError as exc:
        print(f"[fail] {exc}")
        return 2
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    if args.search_mode:
        data_files = [
            split_pickle_path(args.data_path, split)
            for split in requested_splits(True)
        ]
    else:
        data_files = [Path(args.data_path)]
    missing = [str(path) for path in data_files if not path.is_file()]
    if missing:
        print(f"[fail] missing data files: {', '.join(missing)}")
        return 2
    args.data_sha256 = {str(path): sha256_file(path) for path in data_files}

    try:
        model = build_model(args)
    except ValueError as exc:
        print(f"[fail] invalid model config: {exc}")
        return 2

    args.fusion_config = asdict(model.fuser.config)
    run_dir = setup_run_dir(args)
    console_fp = open(run_dir / "console.log", "w")
    sys.stdout = _Tee(sys.__stdout__, console_fp)
    sys.stderr = _Tee(sys.__stderr__, console_fp)

    cuda = torch.cuda.is_available() and not args.no_cuda
    print(f"[run] {run_dir}")
    print(f"[env] device={'cuda' if cuda else 'cpu'}, torch={torch.__version__}")
    print(f"[args] {vars(args)}")

    n_params = sum(p.numel() for p in model.parameters())
    cfg = model.fuser.config
    print(
        f"[model] params={n_params/1e6:.2f}M | d_x={cfg.d_x} d_h={cfg.d_h} "
        f"d_u={cfg.readout.d_u} H={cfg.H} T={cfg.refiner.T} "
        f"L_m={cfg.tower.L_m} K={cfg.K} nbhd={cfg.refiner.neighbourhood} "
        f"kv_layernorm={cfg.refiner.kv_layernorm}"
    )
    if cuda:
        model = model.cuda()

    loader_splits = requested_splits(args.search_mode)
    loaders = get_mosi_loaders(
        args.data_path,
        batch_size=args.batch_size,
        av_mask=args.av_mask,
        splits=loader_splits,
        train_seed=args.seed,
        require_isolated=args.search_mode,
    )
    train_loader, val_loader = loaders[:2]
    test_loader = None if args.search_mode else loaders[2]
    sizes = f"train={len(train_loader.dataset)} val={len(val_loader.dataset)}"
    if test_loader is not None:
        sizes += f" test={len(test_loader.dataset)}"
    print(f"[data] {sizes} train_shuffle_seed={args.seed}")
    target_prior = float(np.median(train_loader.dataset.labels.numpy()))

    scheduler = None
    if args.use_bert:
        optimizer = torch.optim.AdamW(
            build_param_groups(model, args.lr, args.l2, args.bert_lr, args.bert_l2)
        )
        spe = max(len(train_loader), 1)
        total_steps = args.epochs * spe
        warmup_steps = int(args.warmup_ratio * total_steps)
        bert_anneal = (args.bert_anneal_epochs or args.epochs) * spe
        head_anneal = (args.head_anneal_epochs or args.epochs) * spe
        bert_fn = _cosine_lr_lambda(warmup_steps, bert_anneal)
        head_fn = _cosine_lr_lambda(warmup_steps, head_anneal)
        lambdas = [
            bert_fn if g["name"].startswith("b") else head_fn for g in optimizer.param_groups
        ]
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambdas)
        print(
            f"[opt] AdamW param-groups | bert_lr={args.bert_lr} head_lr={args.lr} "
            f"bert_l2={args.bert_l2} l2={args.l2} | warmup {warmup_steps} | "
            f"anneal bert {bert_anneal} / head {head_anneal} -> cosine->0 | "
            f"freeze_bert_epochs={args.freeze_bert_epochs}"
        )
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2)
        print(f"[opt] Adam lr={args.lr} l2={args.l2} (frozen-text baseline)")

    header = (
        f"{'ep':>3} | {'tr_MAE':>7} {'tr_subset':>8} {'tr_gate':>8} {'tr_dec':>8} | "
        f"{'va_MAE':>7} {'va_Cor':>7} {'va_A7':>6} {'vaA2n':>6}"
    )
    if test_loader is not None:
        header += (
            f" | {'te_MAE':>7} {'te_Cor':>7} {'te_A7':>6} {'teA2h':>6} "
            f"{'teA2n':>6} {'teF1n':>6}"
        )
    header += f" | {'t':>5}"
    print(
        f"[loss] main=L1 label_weight_alpha={args.label_weight_alpha} "
        f"ccc_weight={args.ccc_weight} lambda_rank={args.lambda_rank} | "
        f"lambda_subset={args.lambda_subset} lambda_gate={args.lambda_gate} "
        f"gate_eps={args.gate_eps} target_prior={target_prior:.4f} "
        f"lambda_decorr={args.lambda_decorr} decorr_eps={args.decorr_eps}"
    )
    print()
    print(header)
    print("-" * len(header))

    lat_kw = {
        "lambda_subset": args.lambda_subset,
        "lambda_gate": args.lambda_gate,
        "lambda_decorr": args.lambda_decorr,
        "target_prior": target_prior,
        "gate_eps": args.gate_eps,
        "decorr_eps": args.decorr_eps,
    }

    best = {"epoch": 0, "val_mae": float("inf")}
    history: list[dict] = []
    hist_fp = open(run_dir / "history.jsonl", "w")
    patience_ctr = 0

    for e in range(args.epochs):
        if args.use_bert and args.freeze_bert_epochs > 0:
            frozen = e < args.freeze_bert_epochs
            for p in model.bert.parameters():
                p.requires_grad_(not frozen)
            if e == args.freeze_bert_epochs:
                print(f"  [unfreeze] BERT unfrozen at epoch {e+1}")
        t0 = time.time()
        tr = run_epoch(
            model,
            train_loader,
            optimizer,
            train=True,
            cuda=cuda,
            grad_clip=args.grad_clip,
            scheduler=scheduler,
            use_bert=args.use_bert,
            label_weight_alpha=args.label_weight_alpha,
            ccc_weight=args.ccc_weight,
            lambda_rank=args.lambda_rank,
            **lat_kw,
        )
        va = run_epoch(
            model,
            val_loader,
            optimizer,
            train=False,
            cuda=cuda,
            use_bert=args.use_bert,
            **lat_kw,
        )
        te = None
        if test_loader is not None:
            te = run_epoch(
                model,
                test_loader,
                optimizer,
                train=False,
                cuda=cuda,
                use_bert=args.use_bert,
                **lat_kw,
            )
        dt = time.time() - t0

        rec = {"epoch": e + 1, "train": tr, "val": va, "time": dt}
        if te is not None:
            rec["test"] = te
        history.append(rec)
        if hist_fp is not None:
            hist_fp.write(json.dumps(rec) + "\n")
            hist_fp.flush()

        improved = va["MAE"] < best["val_mae"] - 1e-6
        if improved:
            best = {"epoch": e + 1, "val_mae": va["MAE"]}
            patience_ctr = 0
            if args.save_ckpt:
                torch.save(model.state_dict(), run_dir / "ckpt" / "best_val_mae.pt")
        else:
            patience_ctr += 1

        lat_cols = f"{tr['subset']:>8.4f} {tr['gate']:>8.4f} {tr['decorr']:>8.4f} "
        line = (
            f"{e+1:>3} | {tr['MAE']:>7.4f} {lat_cols}| "
            f"{va['MAE']:>7.4f} {va['Corr']:>7.4f} "
            f"{100*va['Acc_7']:>6.2f} {100*va['Non0_Acc_2']:>6.2f}"
        )
        if te is not None:
            line += (
                f" | {te['MAE']:>7.4f} {te['Corr']:>7.4f} {100*te['Acc_7']:>6.2f} "
                f"{100*te['Has0_Acc_2']:>6.2f} {100*te['Non0_Acc_2']:>6.2f} "
                f"{100*te['Non0_F1']:>6.2f}"
            )
        print(line + f" | {dt:>5.1f}" + ("  *" if improved else ""))

        if patience_ctr >= args.patience:
            print(f"[early-stop] no val-MAE improvement for {args.patience} epochs")
            break

    if hist_fp is not None:
        hist_fp.close()

    print()
    keys = list(HIGHER_IS_BETTER.keys())

    def val_per_metric_best() -> dict:
        out = {}
        for k in keys:
            choose = max if HIGHER_IS_BETTER[k] else min
            v, ep = choose(((h["val"][k], h["epoch"]) for h in history), key=lambda x: x[0])
            out[k] = (v, ep)
        return out

    def fmt_pm(pm: dict) -> str:
        return " ".join(
            (
                f"{k}={pm[k][0]:.4f}@e{pm[k][1]}"
                if k in ("MAE", "Corr")
                else f"{k}={100 * pm[k][0]:.2f}@e{pm[k][1]}"
            )
            for k in keys
        )

    bv = next(h for h in history if h["epoch"] == best["epoch"])
    val_pm = val_per_metric_best()

    print(f"[best-val epoch={bv['epoch']}] (selected by val MAE, min_delta=1e-6)")
    print(f"  val : {format_metrics(bv['val'])}")
    if test_loader is not None:
        print(f"  test: {format_metrics(bv['test'])}   <- val-selected headline")
    print(f"  val per-metric best: {fmt_pm(val_pm)}")

    summary = {
        "run_id": run_dir.name,
        "model": "LatFuse",
        "search_mode": args.search_mode,
        "selected": "val_mae_min_delta_1e-6",
        "best_val_epoch": bv["epoch"],
        "best_val": {"val": bv["val"]},
        "val_per_metric_best": {k: list(v) for k, v in val_pm.items()},
    }
    if test_loader is not None:
        summary["best_val"]["test"] = bv["test"]
    summary["lambdas"] = {
        "subset": args.lambda_subset,
        "gate": args.lambda_gate,
        "gate_eps": args.gate_eps,
        "target_prior": target_prior,
        "decorr": args.lambda_decorr,
        "decorr_eps": args.decorr_eps,
    }
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[run] artifacts -> {run_dir} "
        f"(args.json, history.jsonl, summary.json, console.log"
        f"{', ckpt/best_val_mae.pt' if args.save_ckpt else ''})"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[interrupted]")
        sys.exit(130)
