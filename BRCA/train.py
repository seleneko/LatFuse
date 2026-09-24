from __future__ import annotations


if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _project_root = _Path(__file__).resolve().parents[1]
    _sys.path.insert(0, str(_project_root.parent))
    __package__ = f"{_project_root.name}.BRCA"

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
import torch.nn.functional as F
from .dataloader import (
    CLASS_NAMES,
    D_ENC,
    DEFAULT_NORMALIZE,
    DEFAULT_PROTOCOL,
    DEFAULT_ROOT,
    NORMALIZE_MODES,
    NUM_CLASS,
    PROTOCOLS,
    M,
    get_brca_loaders,
)
from .metrics import HIGHER_IS_BETTER, eval_brca_classification, format_metrics
from .model import BrcaModel
from ..utils import sha256_file
from ..model import FusionConfig
from ..model.context.encoder import ENCODER_KINDS
from ..model.encoders.config import (
    add_perceiver_args, perceiver_config_from_args,
)
from ..model.losses import lattice_losses, validate_objective_config

MONITOR_HIGHER = {**HIGHER_IS_BETTER, "loss": False}
CLASS_WEIGHT_MODES = ("balanced", "mogonet", "none")
SCHEDULERS = ("step", "cosine", "none")


def request_test_split(search_mode: bool) -> bool:
    return not search_mode


def build_param_groups(model, lr, l2):

    extra_no_decay = model.no_weight_decay_ids()

    def no_decay(p):
        return p.ndim <= 1 or id(p) in extra_no_decay

    groups = {"d": [], "n": []}
    for _name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        groups["n" if no_decay(p) else "d"].append(p)

    spec = [("d", lr, l2), ("n", lr, 0.0)]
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


def balanced_class_weight(labels: np.ndarray, num_class: int = NUM_CLASS) -> np.ndarray:

    counts = np.bincount(np.asarray(labels), minlength=num_class).astype(np.float64)
    return len(labels) / (num_class * np.maximum(counts, 1.0))


def mogonet_class_weight(labels: np.ndarray, num_class: int = NUM_CLASS) -> np.ndarray:

    counts = np.bincount(np.asarray(labels), minlength=num_class).astype(np.float64)
    return counts / len(labels)


def class_weight_vector(
    mode: str, labels: np.ndarray, num_class: int = NUM_CLASS
) -> np.ndarray | None:

    if mode == "none":
        return None
    if mode == "balanced":
        return balanced_class_weight(labels, num_class)
    if mode == "mogonet":
        return mogonet_class_weight(labels, num_class)
    raise ValueError(f"class_weight must be one of {CLASS_WEIGHT_MODES}, got {mode!r}")


def make_ce(weight: torch.Tensor | None):

    def ce_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(pred, target, weight=weight, reduction="none")

    return ce_per_sample


def run_epoch(
    model,
    loader,
    optimizer,
    train: bool,
    cuda: bool,
    ce_fn,
    grad_clip: float = 0.0,
    lambda_subset: float = 0.0,
    lambda_decorr: float = 0.0,
    decorr_eps: float = 1e-6,
    lambda_feature_gate: float = 0.0,
) -> dict:
    model.train() if train else model.eval()

    preds_all, truth_all = [], []
    loss_sum = subset_sum = decorr_sum = fgate_sum = 0.0
    n_seen = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x1, x2, x3, token_valid, label, _idx in loader:
            if cuda:
                x1, x2, x3 = x1.cuda(), x2.cuda(), x3.cuda()
                token_valid, label = token_valid.cuda(), label.cuda()
            if train:
                optimizer.zero_grad()

            out = model(x1, x2, x3, token_valid)
            loss = ce_fn(out.logits, label).mean()

            lat = lattice_losses(
                out.fusion,
                label,
                ce_fn,
                lambda_subset=lambda_subset,
                lambda_gate=0.0,
                lambda_decorr=lambda_decorr,
                target_prior=None,
                decorr_eps=decorr_eps,
                train=train,
            )
            g = out.fusion.feature_gate_mean
            fgate = g.mean(dim=0).sum() if g is not None else None

            if train:
                if lambda_subset > 0:
                    loss = loss + lambda_subset * lat.subset
                if lambda_decorr > 0:
                    loss = loss + lambda_decorr * lat.decorr
                if fgate is not None and lambda_feature_gate > 0:
                    loss = loss + lambda_feature_gate * fgate

            bs = int(label.shape[0])
            loss_sum += float(loss.item()) * bs
            subset_sum += float(lat.subset.item()) * bs
            decorr_sum += float(lat.decorr.item()) * bs
            if fgate is not None:
                fgate_sum += float(fgate.item()) * bs
            n_seen += bs

            if train:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            preds_all.append(out.logits.detach().argmax(-1).cpu())
            truth_all.append(label.detach().cpu())

    metrics = eval_brca_classification(torch.cat(preds_all), torch.cat(truth_all))
    n = max(n_seen, 1)
    metrics["loss"] = loss_sum / n
    metrics["subset"] = subset_sum / n
    metrics["decorr"] = decorr_sum / n
    metrics["feature_gate"] = fgate_sum / n
    return metrics


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--no-cuda", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=0, help="model init / shuffle seed")
    p.add_argument(
        "--split-seed",
        type=int,
        default=0,
        help="stratified train/val split seed; kept separate from --seed so that "
        "split variance and init variance do not mix",
    )
    p.add_argument("--data-root", type=str, default=DEFAULT_ROOT)
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--runs-root", type=str, default=None)
    p.add_argument("--no-save-ckpt", dest="save_ckpt", action="store_false", default=True)

    p.add_argument(
        "--protocol",
        type=str,
        default=DEFAULT_PROTOCOL,
        choices=PROTOCOLS,
        help="full: train on all 612, no early stop, report the last epoch "
        "(comparable to MOGONET/MM-Dynamics). holdout: carve a stratified val "
        "out of the 612, select the epoch on val, report test at that epoch",
    )
    p.add_argument("--val-frac", type=float, default=0.15, help="holdout only")
    p.add_argument(
        "--search-mode",
        action="store_true",
        default=False,
        help="never construct or inspect the test split; full protocol still "
        "trains all 612 samples and saves last.pt",
    )

    p.add_argument("--normalize", type=str, default=DEFAULT_NORMALIZE, choices=NORMALIZE_MODES)
    p.add_argument(
        "--class-weight",
        type=str,
        default="balanced",
        choices=CLASS_WEIGHT_MODES,
        help="direction of the per-class CE weight, applied to BOTH L_main and "
        "L_subset. balanced = n/(K*count_c), up-weights the rare classes. "
        "mogonet = count_c/n, up-weights the majority class (MOGONET/MORE). "
        "none = plain CE (mmdynamics/CLCLSA)",
    )

    p.add_argument("--batch-size", type=int, default=612, help="612 = full batch")
    p.add_argument("--epochs", type=int, default=2500)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--l2", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--scheduler", type=str, default="step", choices=SCHEDULERS)
    p.add_argument("--step-size", type=int, default=500, help="--scheduler step")
    p.add_argument("--gamma", type=float, default=0.2, help="--scheduler step")
    p.add_argument("--warmup-ratio", type=float, default=0.0, help="--scheduler cosine")

    p.add_argument(
        "--monitor",
        type=str,
        default="F1_macro",
        choices=tuple(MONITOR_HIGHER),
        help="holdout only: val quantity driving epoch selection / early stop",
    )
    p.add_argument(
        "--min-delta",
        type=float,
        default=None,
        help="holdout only; default 1/n_val (one sample) -- a quantised metric "
        "over ~92 val samples cannot resolve anything finer",
    )
    p.add_argument("--patience", type=int, default=120, help="holdout only")

    p.add_argument("--d-x", type=int, default=128, help="context width d_x")
    p.add_argument("--d-h", type=int, default=None, help="default: --d-x")
    p.add_argument("--d-u", type=int, default=None, help="default: d_h")
    p.add_argument("--heads", type=int, default=8, help="H")

    p.add_argument(
        "--encoder",
        type=str,
        default="linear",
        choices=(*ENCODER_KINDS, "perceiver"),
    )
    p.add_argument(
        "--encoder-dropout",
        type=float,
        default=0.5,
        help="--encoder mmdynamics: dropout AFTER the ReLU (the reference uses 0.5)",
    )
    p.add_argument(
        "--no-encoder-gate",
        dest="encoder_gate",
        action="store_false",
        default=True,
        help="--encoder mmdynamics: drop the per-feature sigmoid gate, leaving "
        "Linear+ReLU+Dropout",
    )
    p.add_argument(
        "--tower-kind", type=str, default="identity", choices=("identity", "transformer", "bilstm")
    )
    p.add_argument("--tower-layers", type=int, default=1, help="--tower-kind transformer")
    p.add_argument("--drop-tower-attn", type=float, default=0.0)
    p.add_argument("--drop-tower-ffn", type=float, default=0.0)
    p.add_argument(
        "--input-dropout",
        type=float,
        default=0.5,
        help="dropout on the raw omics vectors before the encoder",
    )

    p.add_argument("--refiner-steps", type=int, default=2, help="T refinement steps inside Phi")
    p.add_argument(
        "--neighbourhood", type=str, default="point", choices=("point", "band", "global")
    )
    p.add_argument("--band-radius", type=int, default=0)
    p.add_argument("--refiner-ffn-mult", type=float, default=4.0)
    p.add_argument("--readout-ffn-mult", type=float, default=4.0)


    p.add_argument("--pi-z-kind", type=str, default="none", choices=("sinusoidal", "none"))
    p.add_argument(
        "--mu-kind",
        type=str,
        default="learned",
        choices=("learned", "sinusoidal", "none"),
        help="per-modality additive embedding; 'none' zeroes it, which is what "
        "--encoder mmdynamics wants (its FeatureEncoder bias already plays that "
        "role, and mu is added AFTER the ReLU)",
    )
    p.add_argument(
        "--pos-gate",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        metavar=("MRNA", "METH", "MIRNA"),
        help="per-modality gate on pi_x; 0 0 0 switches it off (at N=1 pi_x[0] is "
        "a constant vector of norm sqrt(d_x/2))",
    )
    p.add_argument("--input-layernorm", action="store_true", default=False)
    p.add_argument("--pretask-norm", action="store_true", default=False)

    p.add_argument("--lambda-subset", type=float, default=0.2)
    p.add_argument("--lambda-decorr", type=float, default=0.0)
    p.add_argument("--decorr-eps", type=float, default=1e-6)
    p.add_argument(
        "--lambda-feature-gate",
        type=float,
        default=1.0,
    )
    p.add_argument("--kv-layernorm", action="store_true", default=False,
                   help="normalize context keys and values before projection")
    add_perceiver_args(p)
    return p


def parse_args(argv=None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def validate_flags(args) -> list[str]:
    msgs: list[str] = []
    try:
        validate_objective_config(
            lambda_subset=args.lambda_subset,
            lambda_gate=0.0,
            lambda_decorr=args.lambda_decorr,
            ccc_weight=0.0,
            lambda_rank=0.0,
        )
    except ValueError as exc:
        raise SystemExit(f"[fail] {exc}") from None

    if args.protocol == "holdout" and not 0.0 < args.val_frac < 1.0:
        raise SystemExit(f"[fail] --val-frac must be in (0, 1), got {args.val_frac}")
    if args.epochs < 1:
        raise SystemExit(f"[fail] --epochs must be >= 1, got {args.epochs}")
    if not 0.0 <= args.input_dropout <= 1.0:
        raise SystemExit(f"[fail] --input-dropout must be in [0, 1], got {args.input_dropout}")
    if args.decorr_eps < 0:
        raise SystemExit("[fail] --decorr-eps must be >= 0")

    if not 0.0 <= args.encoder_dropout <= 1.0:
        raise SystemExit(f"[fail] --encoder-dropout must be in [0, 1], got {args.encoder_dropout}")
    if args.lambda_feature_gate < 0:
        raise SystemExit(f"[fail] --lambda-feature-gate must be >= 0, got {args.lambda_feature_gate}")

    return msgs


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
    name = args.run_name if args.run_name else f"brca-{args.protocol}"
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


def build_fusion_config(args, d_enc=D_ENC) -> FusionConfig:
    perceiver = perceiver_config_from_args(args) if args.encoder == "perceiver" else None
    return FusionConfig(
        d_enc=[args.d_x] * M if perceiver is not None else list(d_enc), M=M, d_x=args.d_x,
        d_h=args.d_h if args.d_h is not None else args.d_x, H=args.heads,
        tower={"kind": args.tower_kind, "L_m": args.tower_layers,
               "attn_dropout": args.drop_tower_attn, "ffn_dropout": args.drop_tower_ffn},
        context={"input_layernorm": args.input_layernorm,
                 "encoder": "linear" if perceiver is not None else args.encoder,
                 "encoder_dropout": args.encoder_dropout, "encoder_gate": args.encoder_gate},
        embed={"pi_z_kind": args.pi_z_kind, "mu_kind": args.mu_kind,
               "pos_gate": tuple(args.pos_gate),
               "max_len": perceiver.num_latents if perceiver is not None else 1},
        refiner={"T": args.refiner_steps, "neighbourhood": args.neighbourhood,
                 "band_radius": args.band_radius, "ffn_mult": args.refiner_ffn_mult,
                 "kv_layernorm": args.kv_layernorm},
        readout={"d_u": args.d_u, "ffn_mult": args.readout_ffn_mult,
                 "pretask_norm": args.pretask_norm},
        head={"task_mode": "global", "d_out": NUM_CLASS},
    )


def build_model(args, d_enc=D_ENC) -> BrcaModel:
    config = build_fusion_config(args, d_enc=d_enc)
    perceiver = perceiver_config_from_args(args) if args.encoder == "perceiver" else None
    return BrcaModel(config=config, input_dropout=args.input_dropout,
                     num_class=NUM_CLASS, perceiver=perceiver, input_dims=d_enc)


def _header(has_val: bool, has_test: bool, has_gate: bool = False) -> str:
    h = f"{'ep':>4} | {'tr_loss':>8} {'tr_ACC':>7} {'tr_subset':>8}"
    if has_gate:
        h += f" {'tr_feature_gate':>8}"
    if has_val:
        h += f" | {'va_loss':>8} {'va_ACC':>7} {'va_F1w':>7} {'va_F1m':>7}"
    if has_test:
        h += f" | {'te_ACC':>7} {'te_F1w':>7} {'te_F1m':>7}"
    return h + f" | {'t':>5}"


def _line(
    e: int, tr: dict, va: dict | None, te: dict | None, dt: float, has_gate: bool = False
) -> str:
    s = f"{e:>4} | {tr['loss']:>8.4f} {100 * tr['ACC']:>7.2f} {tr['subset']:>8.4f}"
    if has_gate:
        s += f" {tr['feature_gate']:>8.4f}"
    if va is not None:
        s += (
            f" | {va['loss']:>8.4f} {100 * va['ACC']:>7.2f} "
            f"{100 * va['F1_weighted']:>7.2f} {100 * va['F1_macro']:>7.2f}"
        )
    if te is not None:
        s += (
            f" | {100 * te['ACC']:>7.2f} {100 * te['F1_weighted']:>7.2f} "
            f"{100 * te['F1_macro']:>7.2f}"
        )
    return s + f" | {dt:>5.1f}"


def main() -> int:
    args = parse_args()
    args.data_root = str(Path(args.data_root).resolve())
    flag_msgs = validate_flags(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    if not os.path.isdir(args.data_root):
        print(f"[fail] missing data dir: {args.data_root}")
        return 2

    suffixes = ("tr",) if args.search_mode else ("tr", "te")
    data_files = [
        Path(args.data_root) / name
        for suffix in suffixes
        for name in (
            f"1_{suffix}.csv",
            f"2_{suffix}.csv",
            f"3_{suffix}.csv",
            f"labels_{suffix}.csv",
        )
    ]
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
    for _msg in flag_msgs:
        print(_msg)

    n_params = sum(p.numel() for p in model.parameters())
    cfg = model.fuser.config
    print(
        f"[model] params={n_params/1e6:.3f}M | d_x={cfg.d_x} d_h={cfg.d_h} "
        f"d_u={cfg.readout.d_u} H={cfg.H} T={cfg.refiner.T} "
        f"tower={cfg.tower.kind}/{cfg.tower.L_m} K={cfg.K} "
        f"nbhd={cfg.refiner.neighbourhood} kv_layernorm={cfg.refiner.kv_layernorm} "
        f"drop_in={args.input_dropout}"
    )
    if model.perceiver is not None:
        print(f"[front encoder] {model.perceiver.describe()}")
    enc = cfg.context.encoder
    print(
        f"[encoder] {enc} d_enc={cfg.d_enc} -> d_x={cfg.d_x}"
        + (
            f" | gate={cfg.context.encoder_gate} relu drop={cfg.context.encoder_dropout} "
            f"bias=True init=xavier_normal | lambda_feature_gate={args.lambda_feature_gate}"
            if enc == "mmdynamics"
            else f" | bias={cfg.context.proj_bias} init=torch-default, no activation"
        )
        + f" | mu={cfg.embed.mu_kind}"
    )
    if cuda:
        model = model.cuda()

    loaders = get_brca_loaders(
        args.data_root,
        protocol=args.protocol,
        val_frac=args.val_frac,
        split_seed=args.split_seed,
        batch_size=args.batch_size,
        normalize=args.normalize,
        with_test=request_test_split(args.search_mode),
        train_seed=args.seed,
    )
    train_loader = loaders["train"]
    val_loader = loaders.get("valid")
    test_loader = loaders.get("test")

    train_labels = train_loader.dataset.labels.numpy()
    n_train = len(train_labels)
    sizes = f"train={n_train}"
    if val_loader is not None:
        sizes += f" valid={len(val_loader.dataset)}"
    if test_loader is not None:
        sizes += f" test={len(test_loader.dataset)}"
    print(f"[data] {sizes} protocol={args.protocol} split_seed={args.split_seed}")
    print(
        f"[data] train class counts={train_loader.dataset.class_counts().tolist()} "
        f"({', '.join(CLASS_NAMES)})"
    )
    if val_loader is not None:
        print(f"[data] valid class counts={val_loader.dataset.class_counts().tolist()}")
    print(
        f"[data] normalize={args.normalize} "
        f"(statistics fitted on the {n_train} training samples only)"
    )

    cw_np = class_weight_vector(args.class_weight, train_labels, NUM_CLASS)
    if cw_np is None:
        cw = None
        print("[loss] class_weight=none (plain CE)")
    else:
        cw = torch.tensor(cw_np, dtype=torch.float32)
        if cuda:
            cw = cw.cuda()
        counts = np.bincount(train_labels, minlength=NUM_CLASS).astype(np.float64)
        mean_w = float(counts @ cw_np / n_train)
        mass = counts * cw_np
        print(
            f"[loss] class_weight={args.class_weight} {np.round(cw_np, 4).tolist()} "
            f"| E[w_y]={mean_w:.4f} | class mass share="
            f"{np.round(mass / mass.sum(), 4).tolist()}"
        )
    ce_fn = make_ce(cw)

    optimizer = torch.optim.AdamW(build_param_groups(model, args.lr, args.l2))
    if args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=args.step_size, gamma=args.gamma
        )
    elif args.scheduler == "cosine":
        warmup = int(args.warmup_ratio * args.epochs)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=_cosine_lr_lambda(warmup, args.epochs)
        )
    else:
        scheduler = None
    n_decay = sum(len(g["params"]) for g in optimizer.param_groups if g["weight_decay"] > 0)
    n_nodecay = sum(len(g["params"]) for g in optimizer.param_groups if g["weight_decay"] == 0)
    print(
        f"[opt] AdamW lr={args.lr} l2={args.l2} (decay {n_decay} / no-decay {n_nodecay} tensors) "
        f"| scheduler={args.scheduler}"
        + (f" step_size={args.step_size} gamma={args.gamma}" if args.scheduler == "step" else "")
        + (f" warmup={int(args.warmup_ratio * args.epochs)}" if args.scheduler == "cosine" else "")
        + f" | batch={args.batch_size} ({math.ceil(n_train / args.batch_size)} step/epoch)"
    )
    print(
        f"[loss] main=CE lambda_subset={args.lambda_subset} "
        f"lambda_decorr={args.lambda_decorr} decorr_eps={args.decorr_eps} "
        f"| L_main and L_subset share one per-sample CE closure (both divided by B)"
    )

    lat_kw = {
        "lambda_subset": args.lambda_subset,
        "lambda_decorr": args.lambda_decorr,
        "decorr_eps": args.decorr_eps,
        "lambda_feature_gate": args.lambda_feature_gate,
    }
    has_gate = args.encoder == "mmdynamics" and args.encoder_gate

    monitor = args.monitor
    higher = MONITOR_HIGHER[monitor]
    min_delta = args.min_delta
    if val_loader is not None and min_delta is None:
        min_delta = 1.0 / len(val_loader.dataset)
    if val_loader is not None:
        print(
            f"[select] monitor=val {monitor} ({'max' if higher else 'min'}) "
            f"min_delta={min_delta:.6f} patience={args.patience}"
        )

    header = _header(val_loader is not None, test_loader is not None, has_gate)
    print()
    print(header)
    print("-" * len(header))

    best = {"epoch": 0, "score": -float("inf") if higher else float("inf")}
    history: list[dict] = []
    hist_fp = open(run_dir / "history.jsonl", "w")
    patience_ctr = 0

    for e in range(args.epochs):
        t0 = time.time()
        tr = run_epoch(
            model,
            train_loader,
            optimizer,
            True,
            cuda,
            ce_fn,
            grad_clip=args.grad_clip,
            **lat_kw,
        )
        va = (
            run_epoch(model, val_loader, optimizer, False, cuda, ce_fn, **lat_kw)
            if val_loader is not None
            else None
        )
        te = (
            run_epoch(model, test_loader, optimizer, False, cuda, ce_fn, **lat_kw)
            if test_loader is not None
            else None
        )
        if scheduler is not None:
            scheduler.step()
        dt = time.time() - t0

        rec = {"epoch": e + 1, "train": tr, "time": dt, "lr": optimizer.param_groups[0]["lr"]}
        if va is not None:
            rec["val"] = va
        if te is not None:
            rec["test"] = te
        history.append(rec)
        hist_fp.write(json.dumps(rec) + "\n")
        hist_fp.flush()

        improved = False
        if va is not None:
            score = va[monitor]
            improved = (
                score > best["score"] + min_delta if higher else score < best["score"] - min_delta
            )
            if improved:
                best = {"epoch": e + 1, "score": score}
                patience_ctr = 0
                if args.save_ckpt:
                    torch.save(model.state_dict(), run_dir / "ckpt" / "best_val.pt")
            else:
                patience_ctr += 1

        print(_line(e + 1, tr, va, te, dt, has_gate) + ("  *" if improved else ""))

        if va is not None and patience_ctr >= args.patience:
            print(f"[early-stop] no val-{monitor} improvement for {args.patience} epochs")
            break

    hist_fp.close()
    if val_loader is None and args.save_ckpt:
        torch.save(model.state_dict(), run_dir / "ckpt" / "last.pt")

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
        return " ".join(f"{k}={100 * pm[k][0]:.2f}@e{pm[k][1]}" for k in keys)

    if val_loader is not None:
        sel_epoch = best["epoch"]
        sel_note = f"val_{monitor}_min_delta_{min_delta:.6g}"
    else:
        sel_epoch = history[-1]["epoch"]
        sel_note = "last_epoch"
    bv = next(h for h in history if h["epoch"] == sel_epoch)

    print(f"[selected epoch={sel_epoch}] ({sel_note})")
    if val_loader is not None:
        print(f"  val : {format_metrics(bv['val'])}")
        print(f"  val per-metric best: {fmt_pm(val_per_metric_best())}")
    if test_loader is not None:
        print(f"  test: {format_metrics(bv['test'])}   <- headline")

    summary = {
        "run_id": run_dir.name,
        "model": "LatFuse",
        "task": "brca",
        "protocol": args.protocol,
        "search_mode": args.search_mode,
        "selected": sel_note,
        "selected_epoch": sel_epoch,
        "epochs_run": history[-1]["epoch"],
        "n_train": n_train,
        "n_valid": len(val_loader.dataset) if val_loader is not None else 0,
        "n_test": len(test_loader.dataset) if test_loader is not None else 0,
        "normalize": args.normalize,
        "normalize_stats_n": n_train,
        "class_weight_mode": args.class_weight,
        "class_weight": None if cw_np is None else cw_np.tolist(),
        "params": n_params,
        "selected_metrics": {"train": bv["train"]},
        "n_tokens": model.n_tokens,
        "encoder": {
            **(model.perceiver.describe() if model.perceiver is not None else {}),
            "kind": args.encoder,
            "dropout": args.perceiver_dropout if model.perceiver is not None else args.encoder_dropout,
            "gate": args.encoder == "mmdynamics" and args.encoder_gate,
            "mu_kind": args.mu_kind,
            "input_dropout": args.input_dropout,
        },
        "lambdas": {
            "subset": args.lambda_subset,
            "decorr": args.lambda_decorr,
            "decorr_eps": args.decorr_eps,
            "feature_gate": args.lambda_feature_gate,
        },
    }
    if val_loader is not None:
        summary["selected_metrics"]["val"] = bv["val"]
        summary["val_per_metric_best"] = {k: list(v) for k, v in val_per_metric_best().items()}
    if test_loader is not None:
        summary["selected_metrics"]["test"] = bv["test"]
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    ckpt_name = "ckpt/best_val.pt" if val_loader is not None else "ckpt/last.pt"
    print(
        f"[run] artifacts -> {run_dir} "
        f"(args.json, history.jsonl, summary.json, console.log"
        f"{', ' + ckpt_name if args.save_ckpt else ''})"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[interrupted]")
        sys.exit(130)
