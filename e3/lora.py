"""Minimal multi-adapter LoRA.

Each wrapped nn.Linear holds one (A, B) pair per adapter name. Which adapter runs is a process-wide
switch set with `use(name)`; `use(None)` runs the frozen base model, which is how the full-context
teacher and the no-memory baseline are computed from the same weights.

Gradient checkpointing is deliberately not supported: recomputation during backward would run with
whatever adapter is active at that moment, not the one used in the forward pass.
"""
import contextlib
import math

import torch
from torch import nn

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_active = [None]


@contextlib.contextmanager
def use(name):
    previous = _active[0]
    _active[0] = name
    try:
        yield
    finally:
        _active[0] = previous


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, names, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        device = base.weight.device
        self.A = nn.ParameterDict({n: nn.Parameter(torch.empty(rank, base.in_features, device=device)) for n in names})
        self.B = nn.ParameterDict({n: nn.Parameter(torch.zeros(base.out_features, rank, device=device)) for n in names})
        for p in self.A.values():
            nn.init.kaiming_uniform_(p, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        name = _active[0]
        if name is None or name not in self.A:
            return y
        # fp32 master weights, compute in the activation dtype to keep saved activations small
        A, B = self.A[name].to(x.dtype), self.B[name].to(x.dtype)
        return y + (self.drop(x) @ A.t()) @ B.t() * self.scale


def inject(model, names, rank, alpha, dropout=0.0, targets=DEFAULT_TARGETS):
    """Freeze `model` and wrap every nn.Linear whose attribute name is in `targets`."""
    model.requires_grad_(False)
    wrapped = 0
    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(parent, child_name, LoRALinear(child, names, rank, alpha, dropout))
                wrapped += 1
    if wrapped == 0:
        raise ValueError(f"no nn.Linear named {targets} found; pass --lora-targets for this architecture")
    return wrapped


def parameters(model, name):
    return [p for m in model.modules() if isinstance(m, LoRALinear) and name in m.A for p in (m.A[name], m.B[name])]


def state_dict(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if ".A." in k or ".B." in k}
