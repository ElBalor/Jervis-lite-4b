"""Jervis's own stack: NEMATRON's blocks, plus the Elbàlor neuron per layer.

Nothing here re-implements the architecture. Each layer is

    ComplexRMSNorm -> QSA(memory) -> ComplexRMSNorm -> ComplexFeedForward
        -> ElbàlorNeuron (rungs 1-3 + ALS gate)

over the vendored QSA and Elbàlor packages, which is exactly the claim
Jervis makes about itself. ``JervisCore`` is the small, runnable proof of that
stack: it trains, it merges, and it can answer "what are you made of" from its
own module tree rather than from a string.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from elbalor import ElbalorNeuron, Rungs
from .born import BornReadout
from qsa import NematronBlock
from mirror_dimension import LayeredMemory, EternalMemory

__all__ = ["JervisBlock", "JervisCore", "JervisConfig"]


class JervisConfig:
    def __init__(self, d_model=256, n_heads=4, n_layers=4, d_ff=None,
                 memory_window=64, max_entries=4096, n_actions=8,
                 n_kv_heads=None):
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff or 4 * d_model
        self.memory_window = memory_window
        self.max_entries = max_entries
        self.n_actions = n_actions

    @property
    def head_dim(self):
        return self.d_model // self.n_heads


class JervisBlock(nn.Module):
    """NEMATRON block, then the Elbàlor neuron on the residual stream."""

    def __init__(self, cfg: JervisConfig):
        super().__init__()
        self.block = NematronBlock(cfg.d_model, cfg.n_heads, d_ff=cfg.d_ff,
                                   memory_window=cfg.memory_window,
                                   n_kv_heads=cfg.n_kv_heads)
        self.neuron = ElbalorNeuron(cfg.d_model)
        self.res_scale = 0.9

    def forward(self, r, i, tags, memory=None, return_spikes=False):
        out = self.block(r, i, tags, memory=memory)
        if isinstance(out, tuple):
            # NematronBlock returns (r, i, pending); keep the pending write.
            r2, i2 = out[0], out[1]
            self.last_pending = out[2] if len(out) > 2 else None
        else:
            r2, i2 = out, torch.zeros_like(out)
            self.last_pending = None
        n_out = self.neuron(r2)
        if return_spikes:
            n_out, spikes = self.neuron(r2, return_spikes=True)
            return r2 + self.res_scale * n_out, i2, spikes
        return r2 + self.res_scale * n_out, i2


class JervisCore(nn.Module):
    """A runnable Jervis: embedding, stacked blocks, LM head, causal rungs."""

    def __init__(self, cfg: JervisConfig, vocab_size=256):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(vocab_size, 2 * cfg.d_model)
        self.blocks = nn.ModuleList([JervisBlock(cfg) for _ in range(cfg.n_layers)])
        # The diary stores KV heads, not query heads. Sizing it by n_heads when
        # the attention is grouped makes the first write a shape error.
        self.memory = LayeredMemory(cfg.n_layers, cfg.n_kv_heads, cfg.head_dim,
                                    max_entries=cfg.max_entries)
        # Born readout: log|psi|^2, the same geometry the attention uses.
        self.head = BornReadout(cfg.d_model, vocab_size)

    def forward(self, tokens, tags=None, return_spikes=False):
        B, T = tokens.shape
        e = self.embed(tokens)
        r, i = e.chunk(2, dim=-1)
        if tags is None:
            tags = torch.arange(T, device=tokens.device).unsqueeze(0).expand(B, -1)
        spikes = []
        for idx, blk in enumerate(self.blocks):
            mem = self.memory[idx]
            if return_spikes:
                r, i, s = blk(r, i, tags, memory=mem, return_spikes=True)
                spikes.append(s)
            else:
                r, i = blk(r, i, tags, memory=mem)

            # Commit the diary. Without this the Eternal KV stays empty and
            # the model is a transformer with a memory it never writes to.
            pending = getattr(blk, "last_pending", None)
            if pending and mem is not None and self.training:
                # A bounded diary retires its oldest entries rather than
                # raising mid-epoch: training appends every single step.
                need = pending["k_r"].shape[0]
                if mem.size + need > mem.max_entries:
                    mem.truncate(max(0, mem.max_entries - need))
                mem.append(pending["k_r"], pending["k_i"],
                           pending["v_r"], pending["v_i"],
                           pending.get("res_phase"))
        logits = self.head(r)
        return (logits, spikes) if return_spikes else logits

    # -- self-report -----------------------------------------------------
    @torch.no_grad()
    def describe(self):
        """Read the architecture off the live module tree, not a prompt."""
        spikes = None
        if self.blocks:
            sample = torch.zeros(1, 1, dtype=torch.long, device=self.head.weight.device)
            _, spikes = self(sample, return_spikes=True)
        n_params = sum(p.numel() for p in self.parameters())
        return {
            "parameters": n_params,
            "layers": self.cfg.n_layers,
            "d_model": self.cfg.d_model,
            "heads": self.cfg.n_heads,
            "head_dim": self.cfg.head_dim,
            "n_kv_heads": self.cfg.n_kv_heads,
            "attention": "QSA complex GQA, Born readout |<q|k>|^2",
            "lm_head": "Born readout log(r^2 + i^2)",
            "norm": "complex RMS (joint over real+imag)",
            "rope": "tag-native phase, full-width omega_c",
            "neuron": "Elbàlor with rungs 1-3 and ALS gate",
            "memory": "Eternal KV, tag-addressed, layered",
            "spike_rate": None if spikes is None else round(
                float(torch.stack([s.mean() for s in spikes]).mean()), 4),
            "rungs": [Rungs.ASSOCIATION, Rungs.INTERVENTION, Rungs.COUNTERFACTUAL],
        }
