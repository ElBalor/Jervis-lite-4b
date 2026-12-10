"""Train the Jervis core for a few steps and draw the real maps.

This exists because the figures must come from live tensors, not from a
screenshot of somebody else's model. It fits in a few hundred MB, so it runs
on a laptop that cannot hold the 0.5B in fp32.

    python scripts/train_core_figures.py --steps 30

Writes ``runs/jervis-core/viz/*.png`` and ``metrics.json``.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from jervis.arch import JervisConfig, JervisCore  # noqa: E402
from jervis.dataset import rows  # noqa: E402
from jervis import viz  # noqa: E402


def build_corpus(max_len=64):
    text = " ".join(r["messages"][-1]["content"] for r in rows())
    chars = sorted(set(text))
    vocab = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([vocab[c] for c in text], dtype=torch.long)
    return ids, vocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--out", default="runs/jervis-core")
    args = ap.parse_args()

    torch.manual_seed(0)
    ids, vocab = build_corpus()
    cfg = JervisConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128,
                       memory_window=32, max_entries=1024, n_kv_heads=2)
    core = JervisCore(cfg, vocab_size=len(vocab))
    opt = torch.optim.AdamW(core.parameters(), lr=args.lr)

    print(f"[core] {sum(p.numel() for p in core.parameters()):,} params · "
          f"{len(vocab)} chars · {len(ids):,} tokens")

    history = []
    core.train()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(ids) - args.seq - 1, (args.batch,))
        x = torch.stack([ids[i:i + args.seq] for i in idx])
        y = torch.stack([ids[i + 1:i + 1 + args.seq] for i in idx])
        logits = core(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0))
        opt.step()

        if step % max(1, args.steps // 6) == 0 or step == 1:
            therm = [float(b.neuron.core.thermal_mag.mean()) for b in core.blocks]
            history.append({"epoch": step, "loss": round(loss.item(), 4),
                            "lr": args.lr, "grad_norm": round(gnorm, 2),
                            "thermal": round(sum(therm) / len(therm), 5)})
            print(f"  step {step:3d}  loss {loss.item():.4f}  "
                  f"thermal {history[-1]['thermal']:.5f}  gnorm {gnorm:.2f}")

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = {"history": history, "params": sum(p.numel() for p in core.parameters()),
               "vocab": len(vocab), "steps": args.steps}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    viz_dir = out / "viz"
    made = []
    made.append(viz.therma_map(
        [b.neuron.core.thermal_mag for b in core.blocks],
        viz_dir / "therma.png",
        title="Jervis core — Elbàlor thermal wall"))

    states = []
    for b in core.blocks:
        c = b.neuron.core
        states.append({
            "C_real": c.C_real.detach(), "C_imag": c.C_imag.detach(),
            "C_do_real": c.C_do_real.detach(), "C_do_imag": c.C_do_imag.detach(),
        })
    made.append(viz.causal_wiring(states, viz_dir / "causality.png",
                                  title="Jervis core — causality wiring"))

    mem = core.memory[0]
    pos = int(mem.kv.pos)
    if pos:
        k_r = mem.kv.k_r[:pos, 0]     # first head, (T, head_dim)
        k_i = mem.kv.k_i[:pos, 0]
        tags = torch.arange(pos)
        made.append(viz.kv_map(k_r, k_i, tags, viz_dir / "mirror_dimension.png",
                               title="Jervis core — Eternal KV / Mirror Dimension"))

    made.append(viz.training_curves(metrics, viz_dir / "training.png"))
    for p in made:
        if p:
            print("wrote", p)


if __name__ == "__main__":
    main()
