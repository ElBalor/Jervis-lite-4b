"""Persistent sensory encoder: spikes -> Mirror Dimension, with utilisation logs.

The SNN is not a demo. It is trained, it holds state, and it writes what it sees
into the same tag-addressed store the language side reads from.

Flow per frame:
    pixels -> EventSNNEncoder (conv + LIF, surrogate gradient)
           -> spike trains        (the raster, and the utilisation metric)
           -> pooled descriptor   (spike counts per channel)
           -> EternalKV write     (tag rotation; recoverable by tag alone)

"Encoder utilisation" is measured, not asserted: the fraction of spiking
channels that emitted at least one spike across the last window. A dead encoder
reads 0.0, a saturated one reads 1.0, and both are visible in the logs.

Training is self-supervised: predict the *next* frame's descriptor from this
one, plus the spike-rate penalty. No labels needed, so the encoder can keep
learning from a live camera.
"""

from __future__ import annotations

import time
from collections import deque

import torch
import torch.nn as nn


from .snn import EventSNNEncoder, spike_rate_loss
from mirror_dimension import EternalMemory

__all__ = ["PersistentSensoryEncoder"]


class PersistentSensoryEncoder(nn.Module):
    def __init__(self, in_ch=3, widths=(16, 32, 64), max_entries=4096,
                 spike_weight=1e-3):
        super().__init__()
        self.encoder = EventSNNEncoder(in_ch=in_ch, widths=widths)
        self.feature_dim = self.encoder.feature_dim
        self.memory = EternalMemory(n_head=1, head_dim=self.feature_dim,
                                    max_entries=max_entries)
        self.probe = nn.Linear(self.feature_dim, self.feature_dim)
        self.spike_weight = spike_weight
        self.window = deque(maxlen=64)
        self.steps = 0

    # -- ingest ---------------------------------------------------------
    def ingest(self, frames):
        """frames: (B,T,C,H,W) or (B,C,H,W) float in [0,1]."""
        if frames.dim() == 4:
            frames = frames.unsqueeze(1)
        spikes = self.encoder.encode(frames)          # (B,T,C,H,W) binary
        desc = self.encoder(frames)                   # (B,T,F) pooled counts

        utilization = float((spikes.sum(dim=0) > 0).float().mean())
        rate = float(spikes.detach().mean())
        self.window.append({"t": time.time(), "utilization": utilization,
                            "rate": rate, "frames": int(spikes.shape[1])})
        self.steps += 1

        # Persist the descriptor of the last frame, tag-addressed.
        last = desc[:, -1]
        zeros = torch.zeros_like(last)
        tags = self.memory.append(
            last.unsqueeze(0).unsqueeze(0), zeros.unsqueeze(0).unsqueeze(0),
            last.unsqueeze(0).unsqueeze(0), zeros.unsqueeze(0).unsqueeze(0))[0]
        return {"descriptor": last.detach(), "utilization": utilization,
                "spike_rate": rate, "tags": tags.detach(),
                "spikes": spikes.detach()}

    def train_step(self, frames, lr=3e-4, opt=None):
        """One self-supervised step: predict next descriptor, stay sparse."""
        if frames.dim() == 4:
            frames = frames.unsqueeze(1)
        spikes = self.encoder.encode(frames)
        desc = self.encoder(frames)
        if desc.shape[1] < 2:
            raise ValueError("need at least two frames to train the encoder")

        pred = self.probe(desc[:, :-1])
        target = desc[:, 1:].detach()
        recon = torch.nn.functional.mse_loss(pred, target)
        loss = recon + spike_rate_loss(spikes, self.spike_weight)

        if opt is None:
            opt = torch.optim.AdamW(self.parameters(), lr=lr)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        opt.step()

        stats = {"loss": float(loss.detach()),
                 "recon": float(recon.detach()),
                 "spike_rate": float(spikes.detach().mean()),
                 "utilization": float((spikes.detach().sum(dim=0) > 0)
                                      .float().mean())}
        self.window.append({"t": time.time(),
                            "utilization": stats["utilization"],
                            "rate": stats["spike_rate"],
                            "frames": int(spikes.shape[1])})
        self.steps += 1
        return stats

    # -- read -----------------------------------------------------------
    def recall(self, tag):
        """Exact descriptor recovery by tag — the Mirror Dimension contract."""
        k_r, k_i, v_r, v_i = self.memory.kv.recover(
            torch.tensor([int(tag)]), keep_rotation=False)
        return v_r.squeeze(0)

    def stats(self):
        if not self.window:
            return {"steps": 0, "utilization": 0.0, "spike_rate": 0.0}
        return {
            "steps": self.steps,
            "utilization": round(sum(w["utilization"] for w in self.window)
                                 / len(self.window), 4),
            "spike_rate": round(sum(w["rate"] for w in self.window)
                                / len(self.window), 5),
            "entries": self.memory.size,
        }
