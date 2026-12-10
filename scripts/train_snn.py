"""Train the Whisper SNN and log it like a first-class model.

    python scripts/train_snn.py --steps 40

Trains the persistent sensory encoder self-supervised (predict the next frame's
descriptor + spike-rate penalty), writes every step to ``runs/snn/metrics.jsonl``,
draws the spike raster and the utilisation curve, and saves the encoder.

The point of the log is that a dead or saturated encoder is visible: utilisation
near 0 means the input is not reaching the neurons, near 1 means everything is
firing and the sparsity claim is false.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from jervis.sensory import PersistentSensoryEncoder  # noqa: E402
from jervis import viz  # noqa: E402


def moving_dot(batch=4, steps=8, size=32, channels=3, seed=None):
    """Synthetic event stream: a bright dot crossing a dark field."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    frames = torch.zeros(batch, steps, channels, size, size)
    for b in range(batch):
        y = torch.randint(size // 4, 3 * size // 4, (1,), generator=g).item()
        for t in range(steps):
            x = int((t + 1) * (size - 2) / (steps + 1))
            frames[b, t, :, y:y + 3, x:x + 3] = 1.0
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="runs/snn")
    args = ap.parse_args()

    torch.manual_seed(0)
    net = PersistentSensoryEncoder(in_ch=3, widths=(16, 32), max_entries=4096)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "metrics.jsonl"
    log_path.write_text("", encoding="utf-8")

    print(f"[snn] params {sum(p.numel() for p in net.parameters()):,} · "
          f"feature_dim {net.feature_dim}")
    history = []
    for step in range(1, args.steps + 1):
        frames = moving_dot(seed=step)
        m = net.train_step(frames, opt=opt)
        m["step"] = step
        history.append(m)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": time.time(), **m}) + "\n")
        if step % max(1, args.steps // 8) == 0 or step == 1:
            print(f"  step {step:3d}  loss {m['loss']:.4f}  "
                  f"util {m['utilization']:.3f}  spikes {m['spike_rate']:.4f}")

    # Persistence check: the descriptor must come back from its tag exactly.
    probe = moving_dot(batch=1, seed=999)
    info = net.ingest(probe)
    tag = int(info["tags"][-1])
    recovered = net.recall(tag)
    err = float((recovered - info["descriptor"][0]).abs().max())
    print(f"[mirror] tag {tag} recovered, max abs error {err:.2e}")

    torch.save(net.state_dict(), out / "sensory.pt")
    (out / "metrics.json").write_text(
        json.dumps({"history": history, "recall_error": err,
                    "stats": net.stats()}, indent=2), encoding="utf-8")

    figures = []
    figures.append(viz.spike_raster(info["spikes"],
                                    out / "viz" / "spike_raster.png"))
    figures.append(viz.snn_curves({"history": history},
                                  out / "viz" / "snn_training.png"))
    for f in figures:
        if f:
            print("wrote", f)
    print(f"[save] {out/'sensory.pt'}")
    print(json.dumps(net.stats(), indent=2))


if __name__ == "__main__":
    main()
