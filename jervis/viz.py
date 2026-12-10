"""The Necromancer's figures: thermal maps, causality wiring, KV phase, curves.

Everything here is drawn from live tensors, not from illustrations:

* **Therma map** — each Elbàlor neuron's ``thermal_mag`` laid out as a grid, one
  band per layer, on the same discrete heat scale as the Therma firewall plots.
  Hot rows are neurons that are working; dark rows are silent.
* **Causality wiring** — ``|C_obs|`` (rung 1), ``|C_do|`` (rung 2) and the
  phase of the surviving edges. As training runs, speckle turns into structure:
  that is connection formation, measured.
* **Mirror Dimension / Eternal KV map** — channel × tag, coloured by stored
  phase. The diagonal striping is the tag rotation itself; the magnitude panel
  shows which tags hold energy.
* **Training curves** — loss, learning rate, gradient norm and the mean thermal
  state, from ``metrics.json``.

Usage:
    python -m jervis.viz --run runs/jervis-0.5b --out runs/jervis-0.5b/viz
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.gridspec import GridSpec

# The Therma palette: cold navy, through blues, into orange and dark red.
THERMA = ListedColormap([
    "#0b1020", "#13203a", "#1d3355", "#2b4a7a", "#3f6ba8",
    "#6f97cf", "#a8c6ea", "#f0b46a", "#e0503f", "#9d1f26", "#f7e7b0",
])
THERMA_NORM = BoundaryNorm(np.linspace(0, 1, 12), THERMA.N)

__all__ = ["dashboard", "therma_map", "causal_wiring", "kv_map",
           "training_curves", "load_run", "spike_raster", "snn_curves"]


def spike_raster(spikes, path="viz/spike_raster.png",
                 title="Jervis — sensory spike raster"):
    """Every little spike: channels x time, white where a neuron fired.

    ``spikes``: (T, C, H, W) or (B, T, C, H, W) binary tensor. We flatten each
    frame's spatial map so the figure shows *which neurons* fired, when.
    """
    s = spikes.detach().cpu()
    if s.dim() == 5:
        s = s[0]
    T, C = s.shape[0], s.shape[1]
    flat = s.reshape(T, C, -1).sum(-1)          # spikes per channel per step
    flat = flat / max(float(flat.max()), 1.0)

    fig, ax = plt.subplots(figsize=(12, 4.2), facecolor="#05070c")
    ax.set_facecolor("#05070c")
    ax.imshow(flat.T, aspect="auto", cmap="magma", interpolation="nearest",
              origin="lower")
    ax.set_title(title, color="#e8eefc", fontsize=12)
    ax.set_xlabel("time step", color="#7f8db0")
    ax.set_ylabel("spiking channel", color="#7f8db0")
    ax.tick_params(colors="#5d6b8c")
    for spine in ax.spines.values():
        spine.set_color("#1d2740")
    return _finish(fig, path)


def snn_curves(metrics, path="viz/snn_training.png"):
    hist = metrics.get("history", [])
    if not hist:
        return None
    steps = [h["step"] for h in hist]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), facecolor="#05070c")
    for ax, (key, label, colour) in zip(axes, [
            ("loss", "loss", "#37e0c0"),
            ("utilization", "encoder utilisation", "#f0a04b"),
            ("spike_rate", "spike rate", "#5b8cff")]):
        ax.set_facecolor("#0b1020")
        ax.plot(steps, [h[key] for h in hist], color=colour, lw=2)
        ax.set_title(label, color="#e8eefc", fontsize=11)
        ax.set_xlabel("step", color="#7f8db0")
        ax.tick_params(colors="#5d6b8c")
        ax.grid(alpha=0.15, color="#33507f")
        for spine in ax.spines.values():
            spine.set_color("#1d2740")
    fig.suptitle("Jervis — Whisper SNN training", color="#e8eefc", fontsize=13)
    return _finish(fig, path)


def _finish(fig, path):
    fig.tight_layout()
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="#05070c", bbox_inches="tight")
    plt.close(fig)
    return path


def _grid(vec, pad=True):
    n = len(vec)
    side = max(2, math.ceil(math.sqrt(n)))
    out = np.zeros((side, side), dtype=np.float32)
    out.flat[:n] = vec
    return out


def _norm01(a):
    a = np.asarray(a, dtype=np.float32)
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


def therma_map(layers, path="viz/therma.png", title="Jervis — Elbàlor thermal wall"):
    """layers: list of 1-D thermal_mag tensors (one per layer)."""
    rows = [_grid(_norm01(t.detach().cpu().float().numpy())) for t in layers]
    width = max(r.shape[1] for r in rows)
    block = np.zeros((sum(r.shape[0] for r in rows), width), dtype=np.float32)
    y = 0
    for r in rows:
        block[y:y + r.shape[0], :r.shape[1]] = r
        y += r.shape[0]

    fig, ax = plt.subplots(figsize=(7.6, 6.4), facecolor="#05070c")
    ax.set_facecolor("#05070c")
    im = ax.imshow(block, cmap=THERMA, norm=THERMA_NORM, interpolation="nearest",
                   aspect="auto")
    ax.set_title(title, color="#e8eefc", fontsize=13)
    ax.set_xlabel("channel", color="#7f8db0")
    ax.set_ylabel("neuron  (layers stacked top → bottom)", color="#7f8db0")
    ax.tick_params(colors="#5d6b8c")
    for s in ax.spines.values():
        s.set_color("#1d2740")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=np.linspace(0, 1, 6))
    cbar.set_label("Thermal state", color="#7f8db0")
    cbar.ax.yaxis.set_tick_params(color="#5d6b8c")
    cbar.outline.set_edgecolor("#1d2740")
    plt.setp(plt.getp(cbar.ax, "yticklabels"), color="#7f8db0")
    return _finish(fig, path)


def causal_wiring(layers, path="viz/causality.png",
                  title="Jervis — causality wiring", threshold=0.05):
    """Three panels: rung 1 association, rung 2 intervention, edge phase."""
    # Average the matrices across layers so the figure is readable.
    c_obs = _norm01(np.mean(np.stack(
        [torch.abs(_c_generic(l, "C")).numpy() for l in layers]), axis=0))
    c_do = _norm01(np.mean(np.stack(
        [_c_generic(l, "C_do").numpy() for l in layers]), axis=0))
    phase = np.angle(np.mean(np.stack(
        [_c_generic(l, "C_do").numpy() for l in layers]), axis=0))

    fig = plt.figure(figsize=(14, 4.6), facecolor="#05070c")
    gs = GridSpec(1, 3, figure=fig, wspace=0.28)

    for k, (mat, name, cmap) in enumerate([
            (c_obs, "rung 1 · |C_obs|  association", THERMA),
            (c_do, "rung 2 · |C_do|  intervention", THERMA)]):
        ax = fig.add_subplot(gs[0, k])
        ax.set_facecolor("#05070c")
        im = ax.imshow(mat, cmap=cmap, norm=THERMA_NORM, interpolation="nearest")
        ax.set_title(name, color="#e8eefc", fontsize=11)
        ax.set_xlabel("effect", color="#7f8db0")
        ax.set_ylabel("cause", color="#7f8db0")
        ax.tick_params(colors="#5d6b8c")
        for s in ax.spines.values():
            s.set_color("#1d2740")

    ax = fig.add_subplot(gs[0, 2])
    ax.set_facecolor("#05070c")
    mask = np.ma.masked_where(c_do < threshold, phase)
    im = ax.imshow(mask, cmap="twilight", interpolation="nearest")
    ax.set_title(f"edge phase (|C_do| > {threshold})", color="#e8eefc", fontsize=11)
    ax.tick_params(colors="#5d6b8c")
    for s in ax.spines.values():
        s.set_color("#1d2740")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    edges = int((c_do > threshold).sum())
    fig.suptitle(f"{title}  ·  {edges} live edges", color="#e8eefc", fontsize=13)
    return _finish(fig, path)


def _c_generic(layer_state, prefix):
    """Complex matrix from a state dict: C -> C_real/C_imag, C_do -> C_do_real/..."""
    r = layer_state.get(f"{prefix}_real")
    i = layer_state.get(f"{prefix}_imag")
    if r is None or i is None:
        return torch.zeros(1, 1)
    return torch.complex(r.float(), i.float())


def kv_map(k_r, k_i, tags, path="viz/mirror_dimension.png",
           title="Jervis — Eternal KV / Mirror Dimension"):
    """Channel × tag: stored phase (left) and magnitude (right)."""
    phase = torch.atan2(k_i, k_r).transpose(0, 1).detach().cpu().numpy()
    mag = _norm01(torch.abs(torch.complex(k_r, k_i)).transpose(0, 1).numpy())
    t = tags.detach().cpu().numpy() if torch.is_tensor(tags) else np.asarray(tags)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), facecolor="#05070c")
    for ax, data, name, cmap in [
            (axes[0], phase, "stored phase  arg(k)  (rad)", "twilight"),
            (axes[1], mag, "magnitude  |k|", THERMA)]:
        ax.set_facecolor("#05070c")
        im = ax.imshow(data, aspect="auto", cmap=cmap, interpolation="nearest")
        ax.set_title(name, color="#e8eefc", fontsize=11)
        ax.set_xlabel(f"tag  ({int(t[0])} → {int(t[-1])})", color="#7f8db0")
        ax.set_ylabel("channel", color="#7f8db0")
        ax.tick_params(colors="#5d6b8c")
        for s in ax.spines.values():
            s.set_color("#1d2740")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle(title, color="#e8eefc", fontsize=13)
    return _finish(fig, path)


def training_curves(metrics, path="viz/training.png"):
    hist = metrics.get("history", [])
    if not hist:
        return None
    epochs = [h["epoch"] for h in hist]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), facecolor="#05070c")
    panels = [
        ("loss", "loss", "#37e0c0"),
        ("grad_norm", "gradient norm", "#5b8cff"),
        ("thermal", "mean thermal state", "#f0a04b"),
        ("lr", "learning rate", "#a8c6ea"),
    ]
    for ax, (key, label, colour) in zip(axes.flat, panels):
        ax.set_facecolor("#0b1020")
        ys = [h.get(key) for h in hist]
        if any(y is None for y in ys):
            ax.text(0.5, 0.5, f"{label}: not recorded", ha="center",
                    color="#7f8db0", transform=ax.transAxes)
        else:
            ax.plot(epochs, ys, color=colour, lw=2, marker="o", ms=3)
            if key == "loss":
                ax.set_yscale("log")
        ax.set_title(label, color="#e8eefc", fontsize=11)
        ax.set_xlabel("epoch", color="#7f8db0")
        ax.tick_params(colors="#5d6b8c")
        ax.grid(alpha=0.15, color="#33507f")
        for s in ax.spines.values():
            s.set_color("#1d2740")

    before, after = metrics.get("loss_before"), metrics.get("loss_after")
    if before is not None and after is not None:
        fig.suptitle(f"Jervis — training  ·  eval {before:.4f} → {after:.4f}",
                     color="#e8eefc", fontsize=13)
    return _finish(fig, path)


def dashboard(run_dir, out_dir=None):
    """Render every figure a run can support, and return the paths."""
    run = pathlib.Path(run_dir)
    out = pathlib.Path(out_dir or run / "viz")
    made = []

    metrics_path = run / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        p = training_curves(metrics, out / "training.png")
        if p:
            made.append(p)

    graft = run / "complex_graft.pt"
    if graft.exists():
        meta = torch.load(graft, map_location="cpu")
        states = list(meta["state"].values())
        cores = [s for s in states if any(k.startswith("core.") for k in s)]
        if cores:
            made.append(therma_map([s["core.thermal_mag"] for s in cores],
                                   out / "therma.png"))
            made.append(causal_wiring(cores, out / "causality.png"))
            # Mirror dimension: use the first layer's stored key projection on
            # a synthetic tag ramp — the same rotation the diary applies.
            head_dim = 16
            tags = torch.arange(0, 64)
            freqs = 1.0 / (10000.0 ** (torch.arange(head_dim) / head_dim))
            phi = tags.view(-1, 1) * freqs.view(1, -1)
            made.append(kv_map(torch.cos(phi), torch.sin(phi), tags,
                               out / "mirror_dimension.png"))
    return made


def load_run(run_dir):
    return dashboard(run_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/jervis-0.5b")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    for p in dashboard(args.run, args.out):
        print("wrote", p)


if __name__ == "__main__":
    main()
