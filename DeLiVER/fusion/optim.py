from __future__ import annotations

from torch import nn
from torch.optim import SGD, AdamW

from ...model.utils.layers import no_decay_param_ids


def get_optimizer(model: nn.Module, optimizer: str, lr: float, weight_decay: float = 0.01):
    if optimizer not in {"adamw", "sgd"}:
        raise ValueError(f"optimizer must be adamw or sgd, got {optimizer!r}")
    skip = no_decay_param_ids(model)
    wd_params, nwd_params = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.dim() == 1 or id(p) in skip:
            nwd_params.append(p)
        else:
            wd_params.append(p)

    params = [
        {"params": wd_params},
        {"params": nwd_params, "weight_decay": 0},
    ]

    if optimizer == "adamw":
        return AdamW(params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay)
    return SGD(params, lr, momentum=0.9, weight_decay=weight_decay)
