from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import torch
from .utils.layers import masked_gram
from torch import Tensor

if TYPE_CHECKING:
    from .utils.types import FusionOutput

LAMBDA_SUBSET_DEFAULT = 0.2
LAMBDA_GATE_DEFAULT = 0.0
LAMBDA_DECORR_DEFAULT = 0.0
GATE_EPS = 1e-6
DECORR_EPS = 1e-6

PerSampleLoss = Callable[[Tensor, Tensor], Tensor]


def l1_per_sample(pred: Tensor, target: Tensor) -> Tensor:
    return (pred.squeeze(-1) - target).abs()


@dataclass(frozen=True)
class LatticeLossOutput:
    subset: Tensor
    gate: Tensor
    decorr: Tensor


def subset_risk_matrix(
    o_subset: Tensor,
    target: Tensor,
    task_loss_fn: PerSampleLoss = l1_per_sample,
    subset_valid: Tensor | None = None,
    n_valid_subset: Tensor | None = None,
) -> Tensor:

    if o_subset.dim() == 4:
        if subset_valid is None or n_valid_subset is None:
            raise ValueError("positionwise o_subset requires subset_valid and n_valid_subset")
        B, K, N, C = o_subset.shape
        if target.shape != (B,):
            raise ValueError(f"target must be ({B},), got {tuple(target.shape)}")
        flat = o_subset.reshape(B * K * N, C)
        y = target.repeat_interleave(K * N)
        per = task_loss_fn(flat, y)
        if per.shape != (B * K * N,):
            raise ValueError(f"task_loss_fn must return ({B * K * N},); got {tuple(per.shape)}")
        per = per.view(B, K, N) * subset_valid.to(per.dtype)
        return per.sum(dim=2) / n_valid_subset.to(per.dtype)

    B, K, C = o_subset.shape
    if target.shape != (B,):
        raise ValueError(f"target must be ({B},), got {tuple(target.shape)}")
    flat = o_subset.reshape(B * K, C)
    y = target.repeat_interleave(K)
    per = task_loss_fn(flat, y)
    if per.shape != (B * K,):
        raise ValueError(
            f"task_loss_fn must return ({B * K},) -- a per-sample loss; got {tuple(per.shape)}"
        )
    return per.view(B, K)


def subset_loss_from_risks(R: Tensor, order_weights: Tensor) -> Tensor:

    if order_weights.shape != R.shape:
        raise ValueError(f"order_weights {tuple(order_weights.shape)} != R {tuple(R.shape)}")
    if not bool(torch.isclose(order_weights.sum(), order_weights.new_tensor(1.0), atol=1e-6)):
        raise ValueError(f"order_weights must sum to 1, got {float(order_weights.sum())}")
    return (R * order_weights).sum()


def subset_loss(ell: Tensor, order_weights: Tensor) -> Tensor:
    return subset_loss_from_risks(ell.mean(dim=0), order_weights)


def predictability_envelope(
    ell: Tensor, ell_prior: Tensor, subset: Tensor, eps: float = GATE_EPS
) -> Tensor:

    a = torch.clamp(1.0 - ell / (ell_prior.unsqueeze(1) + eps), 0.0, 1.0)

    return (subset.to(a.dtype).unsqueeze(0) * a.unsqueeze(1)).amax(dim=-1)


def _edge_terms(A: Tensor, edge_pairs: Tensor) -> tuple[Tensor, Tensor]:

    src, tgt = edge_pairs[:, 0], edge_pairs[:, 1]
    A_U = A.index_select(1, tgt)
    A_V = A.index_select(1, src.clamp(min=0)) * (src >= 0).to(A.dtype)
    return A_U, A_V


def gate_loss(
    gamma_e: Tensor,
    A: Tensor,
    edge_pairs: Tensor,
    edge_weight: Tensor,
    eps: float = GATE_EPS,
) -> Tensor:

    A_U, A_V = _edge_terms(A, edge_pairs)
    resid = A_U * gamma_e - (A_U - A_V)
    return (resid.pow(2) * edge_weight).sum() / ((A_U.pow(2) * edge_weight).sum() + eps)


def decorr_loss(p: Tensor, valid_mask: Tensor | None = None, eps: float = DECORR_EPS) -> Tensor:

    K = p.shape[1]
    if K < 2:
        return p.new_zeros(())
    if p.dtype not in (torch.float32, torch.float64):
        p = p.float()
    if valid_mask is None:
        m = torch.ones(p.shape[0], p.shape[2], dtype=torch.bool, device=p.device)
    else:
        m = valid_mask.bool()
    n_valid = m.sum(dim=1).clamp(min=1).to(p.dtype)
    c = masked_gram(p, m, n_valid)
    diag = torch.diagonal(c, dim1=1, dim2=2)
    denom = torch.sqrt((diag[:, :, None] + eps) * (diag[:, None, :] + eps))
    rho = c / denom
    frob_sq = (rho * rho).sum(dim=(1, 2))
    diag_sq = torch.diagonal(rho, dim1=1, dim2=2).pow(2).sum(dim=-1)
    return ((frob_sq - diag_sq) / (K * (K - 1))).mean()


def _gate_calibration(
    out: "FusionOutput",
    target: Tensor,
    ell: Tensor,
    task_loss_fn: PerSampleLoss,
    *,
    target_prior: float | None,
    eps: float,
    want_grad: bool,
) -> Tensor:

    if out.o_subset.dim() == 4 or target_prior is None:
        return ell.new_zeros(())

    # Treat A and edge_w as constants so gate gradients flow through gamma_e.
    with torch.no_grad():
        prior_pred = torch.full_like(out.o_subset[:, 0], float(target_prior))
        ell_prior = task_loss_fn(prior_pred, target)
        if ell_prior.shape != target.shape:
            raise ValueError("task_loss_fn must return one risk per sample for the prior")
        A = predictability_envelope(ell.detach(), ell_prior, out.subset, eps)
        edge_w = out.subset_valid.index_select(1, out.edge_pairs[:, 1]).any(-1).to(A.dtype)
    gamma_e = out.gamma_e if want_grad else out.gamma_e.detach()
    with torch.set_grad_enabled(torch.is_grad_enabled() and want_grad):
        gate = gate_loss(gamma_e, A, out.edge_pairs, edge_w, eps)
    return gate


def lattice_losses(
    out: "FusionOutput",
    target: Tensor,
    task_loss_fn: PerSampleLoss = l1_per_sample,
    *,
    lambda_subset: float = LAMBDA_SUBSET_DEFAULT,
    lambda_gate: float = LAMBDA_GATE_DEFAULT,
    lambda_decorr: float = LAMBDA_DECORR_DEFAULT,
    target_prior: float | None = None,
    gate_eps: float = GATE_EPS,
    decorr_eps: float = DECORR_EPS,
    train: bool = True,
) -> LatticeLossOutput:


    if out.o_subset.shape[0] != target.shape[0]:
        raise ValueError("batch mismatch between o_subset and target")

    want_subset_grad = train and lambda_subset > 0
    want_gate_grad = train and lambda_gate > 0
    want_decorr_grad = train and lambda_decorr > 0
    positionwise = out.o_subset.dim() == 4
    if positionwise and lambda_gate > 0:
        raise NotImplementedError(
            "positionwise gate calibration is not implemented; "
            "L_gate currently supports global tasks only"
        )

    with torch.set_grad_enabled(torch.is_grad_enabled() and want_subset_grad):
        ell = subset_risk_matrix(
            out.o_subset, target, task_loss_fn, out.subset_valid, out.n_valid_subset
        )
        R_live = ell.mean(dim=0)
        subset = subset_loss_from_risks(R_live, out.order_weights)

    gate = _gate_calibration(
        out, target, ell, task_loss_fn,
        target_prior=target_prior, eps=gate_eps, want_grad=want_gate_grad,
    )

    with torch.set_grad_enabled(torch.is_grad_enabled() and want_decorr_grad):
        decorr = decorr_loss(out.p, out.valid_mask, decorr_eps)

    return LatticeLossOutput(
        subset=subset,
        gate=gate,
        decorr=decorr,
    )


def validate_objective_config(
    *,
    lambda_subset: float,
    lambda_gate: float,
    lambda_decorr: float,
    ccc_weight: float = 0.0,
    lambda_rank: float = 0.0,
) -> None:

    for name, val in (
        ("lambda_subset", lambda_subset),
        ("lambda_gate", lambda_gate),
        ("lambda_decorr", lambda_decorr),
    ):
        if val < 0:
            raise ValueError(f"{name} must be >= 0, got {val}")
    if lambda_gate > 0:
        bad = [n for n, v in (("ccc_weight", ccc_weight), ("lambda_rank", lambda_rank)) if v > 0]
        if bad:
            raise ValueError(
                f"lambda_gate>0 is incompatible with {', '.join(bad)}: "
                "gate calibration requires per-sample risks, but these terms couple samples."
            )
