from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ...model.losses import gate_loss, predictability_envelope, decorr_loss, subset_loss_from_risks


class FusionAuxCriterion(nn.Module):
    def __init__(
        self,
        stitch_module: nn.Module,
        ignore_label: int = 255,
        lambda_subset: float = 0.2,
        lambda_gate: float = 0.0,
        lambda_decorr: float = 0.0,
        target_prior: Optional[Tensor] = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.ignore_label = int(ignore_label)
        self.num_classes = int(stitch_module.cfg.head.d_out)
        self.lambda_subset = float(lambda_subset)
        self.lambda_gate = float(lambda_gate)
        self.lambda_decorr = float(lambda_decorr)
        self.eps = float(eps)
        for name, val in (
            ("lambda_subset", self.lambda_subset),
            ("lambda_gate", self.lambda_gate),
            ("lambda_decorr", self.lambda_decorr),
        ):
            if val < 0:
                raise ValueError(f"{name} must be >= 0, got {val}")
        if self.lambda_gate > 0 and target_prior is None:
            raise ValueError(
                "lambda_gate>0 requires a target prior; run "
                "DeLiVER/tools/compute_target_prior.py and set LOSS_AUX.TARGET_PRIOR"
            )


        self.register_buffer(
            "order_weights", stitch_module.order_weights_trunc.detach().clone(), persistent=False
        )
        self.register_buffer(
            "subset", stitch_module.subset_proper.detach().clone(), persistent=False
        )
        self.register_buffer(
            "edge_pairs", stitch_module.edge_pairs_proper.detach().clone(), persistent=False
        )
        assert abs(float(self.order_weights.sum()) - 1.0) < 1e-6
        if target_prior is not None:
            if not isinstance(target_prior, Tensor):
                raise ValueError("target_prior must be a one-dimensional tensor")
            if target_prior.ndim != 1 or target_prior.numel() != self.num_classes:
                raise ValueError(
                    f"target_prior must have shape ({self.num_classes},), got {tuple(target_prior.shape)}"
                )
            if target_prior.is_complex() or not bool(torch.isfinite(target_prior).all()):
                raise ValueError("target_prior must contain finite real class log probabilities")
            self.register_buffer(
                "target_prior", target_prior.detach().float().clone(), persistent=False
            )
        else:
            self.target_prior = None


    @torch.no_grad()
    def _downsample_labels(self, labels: Tensor, hs: int, ws: int) -> Tensor:

        y = F.interpolate(labels.unsqueeze(1).float(), size=(hs, ws), mode="nearest")
        return y.squeeze(1).long()


    def forward(self, aux: Dict[str, Tensor], labels: Tensor) -> Dict[str, Tensor]:


        if aux["subset_logits"].is_cuda:
            with torch.cuda.amp.autocast(enabled=False):
                return self._forward(aux, labels)
        return self._forward(aux, labels)

    def _forward(self, aux: Dict[str, Tensor], labels: Tensor) -> Dict[str, Tensor]:
        subset_logits = aux["subset_logits"]
        gamma_e = aux["gamma_e"]
        B, Kp, C, Hs, Ws = subset_logits.shape
        if C != self.num_classes:
            raise ValueError(f"subset_logits has {C} classes, expected {self.num_classes}")
        E = int(self.edge_pairs.shape[0])
        assert gamma_e.shape[1] == E, f"gamma_e E={gamma_e.shape[1]} != edge_pairs E={E}"

        y_s = self._downsample_labels(labels, Hs, Ws)
        valid = y_s != self.ignore_label
        n_valid = valid.reshape(B, -1).sum(-1).clamp(min=1)
        has_valid = valid.reshape(B, -1).any(-1)
        sb = has_valid.float()


        need_subset_grad = self.training and self.lambda_subset > 0
        with torch.set_grad_enabled(torch.is_grad_enabled() and need_subset_grad):
            logits_flat = subset_logits.float().reshape(B * Kp, C, Hs, Ws)
            target_rep = (
                y_s.unsqueeze(1).expand(B, Kp, Hs, Ws).reshape(B * Kp, Hs, Ws)
            )
            ce = F.cross_entropy(
                logits_flat, target_rep, reduction="none", ignore_index=self.ignore_label
            )
            ell = ce.reshape(B, Kp, Hs * Ws).sum(-1) / n_valid.unsqueeze(1).float()


            R = (ell * sb.unsqueeze(1)).sum(0) / sb.sum().clamp(min=1.0)
            loss_subset = subset_loss_from_risks(R, self.order_weights)


        if self.lambda_gate > 0:
            with torch.no_grad():
                logp = self.target_prior
                idx = y_s.clamp(min=0, max=logp.numel() - 1)
                prior_pix = (-logp[idx]) * valid.float()
                prior_ell = prior_pix.reshape(B, -1).sum(-1) / n_valid.float()
                A = predictability_envelope(ell.detach(), prior_ell, self.subset, self.eps)
                A = A * sb.unsqueeze(1)
                edge_w = sb.unsqueeze(1).expand(B, E)
            g = gamma_e if self.training else gamma_e.detach()
            loss_gate = gate_loss(g, A, self.edge_pairs, edge_w, self.eps)
        else:
            loss_gate = subset_logits.new_zeros(())


        if self.lambda_decorr > 0:
            loss_decorr = decorr_loss(aux["p"], None, self.eps)
        else:
            loss_decorr = subset_logits.new_zeros(())

        aux_total = (
            self.lambda_subset * loss_subset
            + self.lambda_gate * loss_gate
            + self.lambda_decorr * loss_decorr
        )
        return {
            "aux_total": aux_total,
            "subset": loss_subset.detach(),
            "gate": loss_gate.detach(),
            "decorr": loss_decorr.detach(),
        }
