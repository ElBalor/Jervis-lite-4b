"""Phantom Gate as a residual memory branch on the top decoder layers.

Phantom Gate (``phantom-gate`` on PyPI) is a complex delta-rule memory whose
forget step is a rotation (``|R| = 1``) instead of a decay. It is a *separate*
memory from the complex QSA path and from the Eternal KV diary:

* the complex graft re-weights attention,
* the diary addresses attention state by tag,
* this branch reads and writes a ``(rank, rank)`` complex state per layer.

The branch is additive and near-invisible at step 0 (the readout is initialised
with a small weight), so a run without ``--phantom-gate`` is bit-identical to
one before this file existed.

The branch state is deliberately reset between training steps. Carrying a fast
state across steps would leak the previous batch into the next one.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn

__all__ = [
    "PhantomBranch",
    "apply_phantom_gate",
    "reset_phantom_gate",
    "save_phantom_gate",
    "load_phantom_gate",
    "phantom_param_report",
]


class PhantomBranch(nn.Module):
    """One Phantom Gate memory, wrapped as a residual branch.

    The memory runs in float32 internally (``high_precision`` follows the
    caller). Only its *output* is cast to the model dtype, so a bf16 model does
    not lose the complex phase to rounding.
    """

    def __init__(self, d_model: int, rank: int = 16, n_bands: int = 3,
                 forget: str = "bands", phase: str = "learned",
                 chunk: int = 32, high_precision: bool = True,
                 init_scale: float = 1e-4, unit_band: bool = True,
                 read_weight: bool = True):
        super().__init__()
        from phantom_gate.lm import DeltaMemory

        self.d_model = d_model
        self.rank = rank
        self.mem = DeltaMemory(
            d_model, n_head=1, rank=rank, d_v=rank, chunk=chunk,
            forget=forget, phase=phase, n_bands=n_bands,
            slow_clock=True, high_precision=high_precision,
            unit_band=unit_band, read_weight=read_weight)
        # Small, not zero. A zero readout would be invisible at step 0 but it
        # would also block the gradient, and then the memory never trains.
        nn.init.normal_(self.mem.out.weight, std=init_scale)
        self._state = None

    def forward(self, h: torch.Tensor, positions=None) -> torch.Tensor:
        x = h.float() if h.dtype != torch.float32 else h
        out, self._state = self.mem(x, self._state, positions)
        return out.to(h.dtype)

    def reset(self) -> None:
        self._state = None


def _blocks(model):
    for attr in ("model", "transformer", "base_model"):
        inner = getattr(model, attr, None)
        if inner is None:
            continue
        layers = getattr(inner, "layers", None)
        if layers is None:
            layers = getattr(inner, "h", None)
        if layers is not None:
            return layers
    return None


def apply_phantom_gate(model, num_upper_layers: int = 4, rank: int = 16,
                       n_bands: int = 3, forget: str = "bands",
                       phase: str = "learned", chunk: int = 32,
                       high_precision: bool | None = None,
                       unit_band: bool = True, read_weight: bool = True):
    """Attach one :class:`PhantomBranch` to each of the top N decoder layers.

    Returns the list of branches. Keep it: the branches hold the only copy of
    the trainable memory parameters, and the trainer must add them to the
    optimizer by hand (they are not children of ``model``).
    """
    blocks = _blocks(model)
    if blocks is None:
        raise AttributeError("no decoder layer list found (model.model.layers)")
    if high_precision is None:
        high_precision = not torch.cuda.is_available()
    _cfg = getattr(model.config, "text_config", model.config)
    d_model = int(getattr(_cfg, "hidden_size"))

    branches = []
    for idx in range(max(0, len(blocks) - num_upper_layers), len(blocks)):
        base = blocks[idx]
        branch = PhantomBranch(d_model, rank=rank, n_bands=n_bands,
                               forget=forget, phase=phase, chunk=chunk,
                               high_precision=high_precision,
                               unit_band=unit_band,
                               read_weight=read_weight)
        anchor = next(base.parameters(), None)
        if anchor is not None:
            # Device only. The branch keeps float32 weights on purpose; its
            # forward casts the hidden state in and the delta out.
            branch.to(device=anchor.device)

        def hook(_module, _inputs, output, branch=branch):
            if isinstance(output, tuple):
                h, rest = output[0], output[1:]
                return (h + branch(h),) + tuple(rest)
            return output + branch(output)

        base.register_forward_hook(hook)
        branches.append(branch)
    return branches


def reset_phantom_gate(branches) -> None:
    for branch in branches:
        branch.reset()


def save_phantom_gate(branches, folder) -> str:
    """Write the branches to ``folder/phantom_gate.pt``."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "phantom_gate.pt")
    first = branches[0]
    torch.save({
        "count": len(branches),
        "config": {
            "d_model": first.d_model,
            "rank": first.rank,
            "n_bands": int(first.mem.n_bands),
            "forget": first.mem.forget,
            "phase": first.mem.phase,
            "chunk": int(first.mem.chunk),
            "high_precision": bool(first.mem.cdt == torch.complex128),
            "unit_band": bool(getattr(first.mem, "unit_band", False)),
            "read_weight": bool(getattr(first.mem, "read_weight", False)),
        },
        "state": {f"branch{i}": b.state_dict() for i, b in enumerate(branches)},
    }, path)
    return path


def load_phantom_gate(model, folder):
    """Re-attach the branches saved by :func:`save_phantom_gate`."""
    path = os.path.join(folder, "phantom_gate.pt")
    if not os.path.exists(path):
        return []
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = blob["config"]
    branches = apply_phantom_gate(
        model, num_upper_layers=int(blob["count"]), rank=cfg["rank"],
        n_bands=cfg["n_bands"], forget=cfg["forget"], phase=cfg["phase"],
        chunk=cfg["chunk"], high_precision=cfg["high_precision"],
        unit_band=cfg.get("unit_band", True),
        read_weight=cfg.get("read_weight", True))
    for i, branch in enumerate(branches):
        branch.load_state_dict(blob["state"][f"branch{i}"])
    return branches


def phantom_param_report(branches) -> str:
    n = sum(p.numel() for b in branches for p in b.parameters())
    return f"{len(branches)} branches · {n:,} params"
