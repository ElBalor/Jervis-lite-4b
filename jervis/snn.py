"""Whisper SNN: event-driven sensory front-end.

A 4B model cannot be fed 30 fps of screen and webcam. It does not need to be.
Most frames are the same frame; what matters is the *delta*: the Unity console
turning red, the scene switching, the player's hand moving, an audio spike. So
the front-end is a spiking network on frame differences, and it fires only when
something changed.

Pipeline:

    frames / telemetry  ->  frame-delta features  ->  LIF spike trains
                        ->  event descriptor text  ->  projector -> d_model

The spike is trained with a surrogate gradient (straight-through in the
forward, sigmoid band in the backward), so Stage A can align the projector and
the encoder with ordinary backprop while the forward pass is still binary
spikes.

Two outputs are produced, both used by the agent:

* ``project(x)`` — prefix embeddings, one per timestep, for the model;
* ``describe(x)`` — the ``[SNN_EVENT ...]`` string that goes into the SFT mix,
  so the language side learns what a spike pattern means.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SurrogateSpike", "LIF", "FrameDeltaEncoder", "WhisperSNN",
           "SpikingConvBlock", "EventSNNEncoder", "SensoryProjector",
           "spike_rate_loss"]


class SurrogateSpike(torch.autograd.Function):
    """Binary forward, sigmoid-derivative backward (width controls sharpness)."""

    @staticmethod
    def forward(ctx, v, threshold, width):
        ctx.save_for_backward(v)
        ctx.threshold = threshold
        ctx.width = width
        return (v > threshold).to(v.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        (v,) = ctx.saved_tensors
        band = 1.0 / (1.0 + (torch.abs(v - ctx.threshold) / ctx.width).pow(2))
        return grad_out * band / ctx.width, None, None


class LIF(nn.Module):
    """Leaky integrate-and-fire over the time axis, soft reset.

    ``v <- decay * v + I``; a spike when ``v > threshold``; the threshold is
    subtracted from the membrane on a spike, so a strong input can fire on
    consecutive steps and a weak one decays away without firing at all.
    """

    def __init__(self, decay=0.9, threshold=0.5, width=0.5):
        super().__init__()
        self.decay = decay
        self.threshold = nn.Parameter(torch.tensor(float(threshold)))
        self.width = width

    def forward(self, current):
        B, T, _ = current.shape
        v = current.new_zeros(B, current.shape[-1])
        spikes = []
        for t in range(T):
            v = self.decay * v + current[:, t]
            s = SurrogateSpike.apply(v, self.threshold, self.width)
            v = v - s * self.threshold
            spikes.append(s)
        return torch.stack(spikes, dim=1)


class FrameDeltaEncoder(nn.Module):
    """Turn a frame stream into per-step change features.

    Accepts either raw frames ``(B, T, C, H, W)`` (pooled to a ``grid``) or
    pre-flattened telemetry ``(B, T, F)``. The first frame has no predecessor,
    so its delta is its own magnitude — an episode start is itself an event.
    """

    def __init__(self, grid=8, channels=3, feature_dim=None):
        super().__init__()
        self.grid = grid
        self.channels = channels
        self.feature_dim = feature_dim or channels * grid * grid

    def forward(self, x):
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            x = x.reshape(B * T, C, H, W)
            x = F.adaptive_avg_pool2d(x, (self.grid, self.grid))
            x = x.reshape(B, T, -1)
        if x.dim() != 3:
            raise ValueError(f"expected (B,T,F) or (B,T,C,H,W), got {tuple(x.shape)}")
        delta = torch.zeros_like(x)
        delta[:, 0] = x[:, 0]
        delta[:, 1:] = x[:, 1:] - x[:, :-1]
        return delta.abs()


class WhisperSNN(nn.Module):
    """Frame-delta spiking encoder with an event-descriptor readout."""

    def __init__(self, feature_dim=None, grid=8, channels=3, decay=0.9,
                 threshold=0.5):
        super().__init__()
        self.encoder = FrameDeltaEncoder(grid, channels, feature_dim)
        f = self.encoder.feature_dim
        self.gain = nn.Parameter(torch.ones(f) * 4.0)
        self.lif = LIF(decay=decay, threshold=threshold)
        self.feature_dim = f

    def forward(self, x):
        delta = self.encoder(x)
        current = delta * self.gain
        # Normalise the drive so threshold has a stable meaning across scenes.
        current = current * torch.rsqrt(
            torch.mean(current * current, dim=-1, keepdim=True) + 1e-6)
        return self.lif(current)

    @torch.no_grad()
    def describe(self, x):
        """``[SNN_EVENT motion=0.312 spikes=17/64 ...]`` per timestep."""
        spikes = self(x)
        energy = self.encoder(x).mean(dim=-1)
        counts = spikes.sum(dim=-1)
        out = []
        for b in range(spikes.shape[0]):
            row = []
            for t in range(spikes.shape[1]):
                row.append(
                    f"[SNN_EVENT t={t} motion={energy[b, t].item():.3f} "
                    f"spikes={int(counts[b, t].item())}/{self.feature_dim}]")
            out.append(row)
        return out


class SpikingConvBlock(nn.Module):
    """Conv -> LIF over time, trained by surrogate gradient.

    The forward pass is genuinely binary (spikes are 0/1), and the backward
    pass is the sigmoid band around the threshold. That is what makes the
    encoder *trainable* rather than a fixed event detector: gradient reaches
    the conv weights, the threshold, and everything upstream of the spike.

    The membrane is soft-reset (threshold subtracted), so a strong drive can
    fire on consecutive steps and a weak one decays away without firing — the
    sparsity is a property of the dynamics, not a post-hoc mask.
    """

    def __init__(self, in_ch, out_ch, kernel=3, stride=1, decay=0.95,
                 threshold=0.5, width=0.5):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride, kernel // 2,
                              bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.decay = decay
        self.threshold = nn.Parameter(torch.tensor(float(threshold)))
        self.width = width

    def forward(self, x):
        """x: (B, T, C, H, W) -> spikes (B, T, C_out, H', W')."""
        B, T = x.shape[0], x.shape[1]
        v = None
        out = []
        for t in range(T):
            cur = self.bn(self.conv(x[:, t]))
            v = cur if v is None else self.decay * v + cur
            s = SurrogateSpike.apply(v, self.threshold, self.width)
            v = v - s * self.threshold
            out.append(s)
        return torch.stack(out, dim=1)


class EventSNNEncoder(nn.Module):
    """Stack of spiking conv blocks, pooled to one feature vector per step.

    Matches the event-vision encoder from ``experiments/02_event_snn_classifier``
    (conv + LIF + surrogate gradient) and keeps it graftable: each ``conv`` is
    an ``nn.Conv2d`` that ``graft_conv_encoder`` can wrap.
    """

    def __init__(self, in_ch=2, widths=(16, 32, 64), strides=(1, 2, 2),
                 kernel=3, decay=0.95, threshold=0.5):
        super().__init__()
        blocks = []
        prev = in_ch
        for w, s in zip(widths, strides):
            blocks.append(SpikingConvBlock(prev, w, kernel, s, decay, threshold))
            prev = w
        self.blocks = nn.ModuleList(blocks)
        self.pool = nn.AdaptiveAvgPool2d((3, 3))
        self.feature_dim = prev * 9

    def encode(self, x):
        """Raw spike trains, (B, T, C, H', W') — what the energy penalty reads."""
        if x.dim() == 4:
            x = x.unsqueeze(1)
        h = x
        for block in self.blocks:
            h = block(h)
        return h

    def forward(self, x):
        h = self.encode(x)
        B, T, C, H, W = h.shape
        pooled = self.pool(h.reshape(B * T, C, H, W)).reshape(B, T, -1)
        return pooled

    @torch.no_grad()
    def spike_rate(self, x):
        return self.encode(x).mean().item()


def spike_rate_loss(spikes, weight=1e-3):
    """Energy penalty: high accuracy with minimal firing ("whisper")."""
    return weight * spikes.mean()


class SensoryProjector(nn.Module):
    """Map spike trains into the model's embedding width.

    A spike train is sparse and binary; the projector is what turns it into
    something an embedding stream can carry. This is the only module trained in
    Stage A — the backbone stays frozen.
    """

    def __init__(self, feature_dim, d_model, n_tokens=1):
        super().__init__()
        self.n_tokens = n_tokens
        self.proj = nn.Linear(feature_dim, d_model * n_tokens)
        self.gate = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, spikes):
        B, T, _ = spikes.shape
        h = self.proj(spikes).view(B, T, self.n_tokens, -1)
        return h * (1.0 + self.gate)
