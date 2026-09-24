#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import sys

if not __package__:
    _bundle = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_bundle.parent))
    __package__ = f"{_bundle.name}.MLOmics"

from .pcbench.harness import (
    ResultWriter, add_common_args, class_prior_sample_weight, folds_to_run,
    load_cohort, minmax_train_fit, resolve_device, seed_all,
)
from .pcbench.splits import fold_seed
from ..model.encoders.config import add_perceiver_args, perceiver_config_from_args


def build_parser():
    parser = argparse.ArgumentParser(description="LatFuse on Pan-cancer", allow_abbrev=False)
    add_common_args(parser, default_epochs=2500, baseline_name="LatFuse")
    parser.add_argument("--d-x", type=int, default=256, help="native context width")
    parser.add_argument("--d-h", type=int, default=256, help="native subset-state width")
    parser.add_argument("--d-u", type=int, default=None, help="readout width; defaults to d-h")
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--tower-kind", choices=["transformer", "identity", "bilstm"], default="transformer")
    parser.add_argument("--tower-layers", type=int, default=1)
    parser.add_argument("--tower-ffn-mult", type=float, default=4.0)
    parser.add_argument("--tower-attn-dropout", type=float, default=0.0)
    parser.add_argument("--tower-ffn-dropout", type=float, default=0.0)
    parser.add_argument("--input-layernorm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--context-proj-bias", action="store_true")
    parser.add_argument("--refiner-steps", type=int, default=2)
    parser.add_argument("--refiner-ffn-mult", type=float, default=4.0)
    parser.add_argument("--readout-ffn-mult", type=float, default=4.0)
    parser.add_argument("--pretask-norm", action="store_true")
    parser.add_argument("--pi-z-kind", choices=["sinusoidal", "none"], default="sinusoidal")
    parser.add_argument("--mu-kind", choices=["learned", "sinusoidal", "none"], default="learned")
    parser.add_argument("--pos-gate", type=float, default=0.0)
    parser.add_argument("--encoder", choices=["mmdynamics", "linear", "perceiver"], default="mmdynamics")
    parser.add_argument("--encoder-dim", type=int, default=1000,
                        help="front encoder output width per token (also for Perceiver)")
    parser.add_argument("--encoder-dropout", type=float, default=0.5,
                        help="linear/MMDynamics dropout; Perceiver uses --perceiver-dropout")
    parser.add_argument("--lambda-subset", type=float, default=0.2)
    parser.add_argument("--lambda-decorr", type=float, default=0.0)
    parser.add_argument("--lambda-feature-gate", type=float, default=1.0)
    parser.add_argument("--sample-weight", choices=["class-prior", "uniform"], default="class-prior")
    parser.add_argument("--scaling", choices=["minmax", "none"], default="minmax")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--step-size", type=int, default=500)
    parser.add_argument("--gamma", type=float, default=0.2)
    parser.add_argument("--log-every", type=int, default=0)
    add_perceiver_args(parser)
    return parser


def validate_args(args, parser):
    if args.encoder == "perceiver":
        try:
            perceiver_config_from_args(args)
        except ValueError as exc:
            parser.error(str(exc))
    for name in ("batch_size", "epochs", "encoder_dim", "heads", "step_size", "d_x", "d_h"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be >= 1")
    if args.d_u is not None and args.d_u < 1:
        parser.error("--d-u must be positive")
    if not 0.0 <= args.encoder_dropout <= 1.0:
        parser.error("--encoder-dropout must be in [0, 1]")
    if not math.isfinite(args.pos_gate):
        parser.error("--pos-gate must be finite")
    if args.log_every < 0:
        parser.error("--log-every must be >= 0")
    for name in ("lambda_subset", "lambda_decorr", "lambda_feature_gate", "weight_decay"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    for name in ("lr", "gamma"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name} must be finite and positive")


def build_config(args, M, d_enc, num_class):
    from ..model import FusionConfig
    perceiver = perceiver_config_from_args(args) if args.encoder == "perceiver" else None
    return FusionConfig(
        M=M, d_enc=list(d_enc), d_x=args.d_x, d_h=args.d_h, H=args.heads,
        tower=dict(kind=args.tower_kind, L_m=args.tower_layers,
                   ffn_mult=args.tower_ffn_mult, attn_dropout=args.tower_attn_dropout,
                   ffn_dropout=args.tower_ffn_dropout),
        context=dict(encoder="linear", input_layernorm=args.input_layernorm,
                     proj_bias=args.context_proj_bias),
        embed=dict(pi_z_kind=args.pi_z_kind, mu_kind=args.mu_kind,
                   pos_gate=(float(args.pos_gate),) * M,
                   max_len=perceiver.num_latents if perceiver is not None else 1),
        refiner=dict(T=args.refiner_steps, ffn_mult=args.refiner_ffn_mult, neighbourhood="point"),
        readout=dict(d_u=args.d_u, ffn_mult=args.readout_ffn_mult, pretask_norm=args.pretask_norm),
        head=dict(task_mode="global" if perceiver is not None else "positionwise", d_out=num_class),
    )


def implementation_sha256():
    bundle = Path(__file__).resolve().parents[1]
    paths = list((bundle / "model").rglob("*.py"))
    paths += [Path(__file__), Path(__file__).with_name("model.py"),
              Path(__file__).with_name("encoders.py"),
              Path(__file__).parent / "pcbench/harness.py"]
    digest = hashlib.sha256()
    for path in sorted(set(paths)):
        digest.update(path.relative_to(bundle).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_param_groups(model, weight_decay):
    no_decay = model.no_weight_decay_ids()
    decay, skip = [], []
    for parameter in model.parameters():
        (skip if id(parameter) in no_decay else decay).append(parameter)
    groups = [{"params": decay, "weight_decay": weight_decay}]
    if skip:
        groups.append({"params": skip, "weight_decay": 0.0})
    return groups


def objective(out, auxiliary, target, weight, *, lambda_subset=0.2,
              lambda_decorr=0.0, lambda_feature_gate=1.0):

    import torch.nn.functional as F
    from ..model.losses import decorr_loss, subset_loss_from_risks, subset_risk_matrix
    from .model import classification_logits
    def ce(prediction, labels):
        return F.cross_entropy(prediction, labels, reduction="none")
    main = (ce(classification_logits(out), target) * weight).mean()
    risks = subset_risk_matrix(out.o_subset, target, ce, out.subset_valid, out.n_valid_subset)
    subset = subset_loss_from_risks((risks * weight[:, None]).mean(dim=0), out.order_weights)
    loss = main + lambda_subset * subset
    for term in auxiliary.values():
        loss = loss + lambda_feature_gate * term
    if lambda_decorr > 0:
        loss = loss + lambda_decorr * decorr_loss(out.p, out.valid_mask)
    return loss


def mean_training_sample_weight(labels, splits, n_classes, scheme):

    if scheme == "uniform":
        return 1.0
    if scheme != "class-prior":
        raise ValueError(f"unknown sample-weight scheme {scheme!r}")
    total_weight, total_rows = 0.0, 0
    for _, _, train, _ in splits:
        total_weight += float(class_prior_sample_weight(labels[train], n_classes).sum())
        total_rows += len(train)
    if total_rows == 0:
        raise ValueError("cannot summarize weights without training rows")
    return round(total_weight / total_rows, 9)


def predict_batches(model, arrays, batch_size, device):
    import numpy as np
    import torch
    from .model import classification_logits
    if batch_size < 1:
        raise ValueError("prediction batch_size must be positive")
    if not arrays or any(len(array) != len(arrays[0]) for array in arrays):
        raise ValueError("prediction views must share the sample count")
    predictions = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(arrays[0]), batch_size):
            views = [torch.as_tensor(array[start:start + batch_size], dtype=torch.float32,
                                     device=device) for array in arrays]
            output, _ = model(views)
            predictions.append(classification_logits(output).argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions) if predictions else np.empty(0, dtype=np.int64)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    import numpy as np
    import torch
    from ..model import LatFuse
    from ..model.utils.layers import no_decay_param_ids
    from .encoders import build_encoder
    from .model import OmicsLatFuse
    from .pcbench import data as pcdata

    selected = pcdata.canonical_omics(args.omics.split(",") if args.omics else None)
    if len(selected) < 2:
        parser.error("--omics must select at least two views for LatFuse")
    device = resolve_device(args.device)
    views, names, labels, sample_ids = load_cohort(args)
    n_classes = int(len(np.unique(labels)))
    if int(labels.min()) != 0 or int(labels.max()) != n_classes - 1:
        raise ValueError(f"labels must fill [0, {n_classes})")
    splits, n_folds, n_repeats, folds_path = folds_to_run(args, sample_ids)
    M = len(views)
    input_dims = [int(view.shape[1]) for view in views]
    perceiver = perceiver_config_from_args(args) if args.encoder == "perceiver" else None
    probe_encoder = build_encoder(args.encoder, input_dims, hidden=args.encoder_dim,
                                  dropout=args.encoder_dropout, perceiver=perceiver)
    encoder_config = probe_encoder.describe()
    try:
        config = build_config(args, M, probe_encoder.out_dim, n_classes)
    except ValueError as exc:
        parser.error(f"invalid native FusionConfig: {exc}")
    probe_fusion = LatFuse(config=config)
    n_fusion = sum(parameter.numel() for parameter in probe_fusion.parameters())
    n_params = encoder_config["n_params"] + n_fusion
    n_no_decay = len(probe_fusion.no_weight_decay_ids() | no_decay_param_ids(probe_encoder))
    K = probe_fusion.topology.K
    n_edges = int(probe_fusion.topology.edge_pairs.shape[0])
    del probe_encoder, probe_fusion
    steps = sorted({math.ceil(len(train) / args.batch_size) for _, _, train, _ in splits})
    steps_per_epoch = steps[0] if len(steps) == 1 else steps
    mean_weight = mean_training_sample_weight(labels, splits, n_classes, args.sample_weight)
    print(f"LatFuse: views={M} {names} dims={input_dims} classes={n_classes} device={device}")
    print(f"  encoder: {args.encoder} tokens/view={encoder_config['n_tokens']} "
          f"output_dims={encoder_config['output_dims']}")
    print(f"  fusion: d_x={config.d_x} d_h={config.d_h} d_u={config.readout.d_u} "
          f"H={config.H} K={K} edges={n_edges} parameters={n_params:,}")
    print(f"Protocol: {len(splits)} fold(s) of {n_folds * n_repeats}; {steps_per_epoch} steps/epoch")
    fusion_metadata = asdict(config)
    fusion_metadata["embed"]["pos_gate"] = list(config.embed.pos_gate)
    extra = {
        "fit_saw_test_labels": False, "test_time_coupling": "none",
        "fitted_on_note": "train-only scaling and fitting; per-sample independent inference",
        "vendored": False, "fusion_implementation": "LatFuse", "fusion": fusion_metadata,
        "front_encoder": encoder_config, "n_features": sum(input_dims), "n_tokens": encoder_config["n_tokens"],
        "lambda_subset": args.lambda_subset, "lambda_decorr": args.lambda_decorr,
        "lambda_feature_gate": args.lambda_feature_gate, "lambda_gate": 0.0,
        "loss_fn": "cross_entropy_per_sample", "loss_normalizer": "batch",
        "sample_weight_scheme": "class_prior" if args.sample_weight == "class-prior" else "uniform_ones",
        "sample_weight_applied_to": "main+subset", "mean_sample_weight": mean_weight,
        "sample_weight_mean_scope": "training_rows_over_selected_folds",
        "optimizer": "adam", "lr": args.lr, "weight_decay": args.weight_decay,
        "n_no_decay_tensors": n_no_decay, "n_params_fusion": n_fusion, "n_params_total": n_params,
        "scheduler": "steplr", "scheduler_step_size": args.step_size,
        "scheduler_gamma": args.gamma, "lr_schedule_unit": "epoch", "batch_size": args.batch_size,
        "steps_per_epoch": steps_per_epoch,
        "optimizer_steps_per_fold": args.epochs * steps_per_epoch if isinstance(steps_per_epoch, int)
                                     else [args.epochs * step for step in steps_per_epoch],
        "drop_last": False, "amp": False, "model_selection": "final_epoch",
        "input_scaling": "minmax_train_fit" if args.scaling == "minmax" else "none",
        "minmax_eps": 1e-10, "device": str(device), "implementation_sha256": implementation_sha256(),
    }
    writer = ResultWriter(args, baseline="LatFuse", splits=splits, n_folds_full=n_folds,
                          n_repeats_full=n_repeats, folds_path=folds_path, view_names=names,
                          fitted_on="train", extra=extra)
    for repeat, fold, train, test in splits:
        seed_all(fold_seed(repeat, fold, writer.seed_base))
        training_views, test_arrays = [], []
        for values in views:
            if args.scaling == "minmax":
                a, b = minmax_train_fit(values[train].astype("float64"), values[test].astype("float64"))
            else:
                a, b = values[train], values[test]
            training_views.append(torch.FloatTensor(a).to(device))
            test_arrays.append(b)
        targets = torch.LongTensor(labels[train]).to(device)
        sample_weights = (class_prior_sample_weight(labels[train], n_classes)
                          if args.sample_weight == "class-prior" else np.ones(len(train), dtype="float64"))
        weights = torch.FloatTensor(sample_weights).to(device)
        model = OmicsLatFuse(input_dims, config, encoder=args.encoder,
                            encoder_dim=args.encoder_dim, encoder_dropout=args.encoder_dropout,
                            perceiver=perceiver).to(device)
        optimizer = torch.optim.Adam(build_param_groups(model, args.weight_decay), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
        for epoch in range(args.epochs):
            model.train()
            permutation = torch.randperm(len(train)).to(device)
            running = 0.0
            for start in range(0, len(train), args.batch_size):
                indices = permutation[start:start + args.batch_size]
                batch = [view.index_select(0, indices) for view in training_views]
                output, auxiliary = model(batch)
                loss = objective(output, auxiliary, targets.index_select(0, indices), weights.index_select(0, indices),
                                 lambda_subset=args.lambda_subset, lambda_decorr=args.lambda_decorr,
                                 lambda_feature_gate=args.lambda_feature_gate)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if args.log_every:
                    running += float(loss.detach()) * indices.numel()
            scheduler.step()
            if args.log_every and (epoch + 1) % args.log_every == 0:
                print(f"    r{repeat} f{fold} epoch {epoch + 1}/{args.epochs} "
                      f"loss={running / len(train):.4f} lr={optimizer.param_groups[0]['lr']:.3e}", flush=True)
        output = auxiliary = loss = permutation = indices = batch = None
        prediction = predict_batches(model, test_arrays, args.batch_size, device)
        if prediction.ndim != 1 or len(prediction) != len(test):
            raise ValueError(f"expected ({len(test)},) predictions, got {prediction.shape}")
        writer.add(labels[test], prediction, repeat, fold)
        del model, optimizer, scheduler, training_views, test_arrays, targets, weights, output
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return writer.finish()


if __name__ == "__main__":
    main()
