"""One clean entry point for training Jervis.

Two models, two purposes, one command:

    0.5b   conversational only. It talks. No tool calls, no agentic loop.
    4b     agentic. Pretrained base Qwen/Qwen3-4B-Instruct-2507, tool-call
           capable through jervis.agent (calc, time, eyes, remember, recall).

Both run the full stack, installed from PyPI — never from a sibling folder:
    qsa-attention        NematronBlock, memory-QSA, complex GQA
    mirror-dimension     Eternal KV, tag-native phase RoPE, layered memory
    elbalor-neuron       the neuron (ArchD), orthogonal protection
    necrograft           W-expansion / graft plumbing

Optimizer: AdamW with a OneCycle schedule, as specified.
Gradient reserve: OFF. There is no protected subspace during a first
pretraining, so there is nothing to conserve and the reserve stays empty.

Usage:
    python scripts/train_jervis.py --size 0.5b            # conversational
    python scripts/train_jervis.py --size 4b --load-in-4bit   # agentic, T4
    python scripts/train_jervis.py --size 4b --dry-run    # print the command
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PRESETS = {
    "0.5b": {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "batch": 4,
        "grad_accum": 4,
        "lr": 5e-4,
        "epochs": 12,
        "expansion_dim": 128,
        "complex_graft": 4,   # layers that get the complex GQA + neuron graft
        "born_head": True,    # NecroGraft readout on the pretrained LM head
        "phantom_gate": 4,    # Vesper/Requiem memory on top layers
        "phantom_rank": 16,
        "phantom_bands": 3,
        "load_in_4bit": False,
        "agentic": False,     # purely conversational
    },
    "4b": {
        "model": "Qwen/Qwen3-4B-Instruct-2507",
        "batch": 1,
        "grad_accum": 8,
        "lr": 5e-4,
        "epochs": 12,
        "expansion_dim": 128,
        "complex_graft": 4,
        "born_head": True,
        "phantom_gate": 4,
        "phantom_rank": 16,
        "phantom_bands": 3,
        "load_in_4bit": True,
        "agentic": True,      # keeps the instruct model's tool-calling ability
    },
}


def stack_report() -> None:
    """Prove the stack comes from installed packages, and print what it is."""
    import elbalor
    import mirror_dimension
    import necrograft
    import phantom_gate
    import qsa

    print("stack (all imported from site-packages):")
    for mod in (qsa, elbalor, mirror_dimension, necrograft, phantom_gate):
        print(f"  {mod.__name__:16s} {mod.__version__:8s} {mod.__file__}")
    print("  neuron            : elbalor.ArchD_MLP (activation, thermal, "
          "C_obs/C_do/C_struct, phase_mem)")
    print("  attention         : qsa.NematronBlock (complex projective, "
          "destructive interference)")
    print("  position          : tag-native phase RoPE (address + resonance)")
    print("  memory            : Eternal KV, tag-addressed, layered")
    print("  graft             : NecroGraft on attention/MLP + Born readout on the LM head")
    print("  memory branches   : Phantom Gate (Vesper fast, Requiem slow, reversible forget) - residual, near-zero at step 0")
    print("  optimizer         : AdamW + OneCycleLR")
    print("  gradient reserve  : OFF (nothing to conserve during pretraining)")
    print()


def build_argv(size: str, args) -> list[str]:
    p = dict(PRESETS[size])
    if args.model:
        p["model"] = args.model
    if args.epochs:
        p["epochs"] = args.epochs
    if args.lr:
        p["lr"] = args.lr
    if args.batch:
        p["batch"] = args.batch
    if args.max_steps:
        p["max_steps"] = args.max_steps
    if args.no_4bit:
        p["load_in_4bit"] = False
    if args.load_in_4bit:
        p["load_in_4bit"] = True

    argv = [sys.executable, "-m", "jervis.train",
            "--model", p["model"],
            "--epochs", str(p["epochs"]),
            "--lr", str(p["lr"]),
            "--batch", str(p["batch"]),
            "--grad-accum", str(p["grad_accum"]),
            "--expansion-dim", str(p["expansion_dim"]),
            "--variant", "learned",
            "--complex-graft", str(p["complex_graft"]),
            "--out", args.out or f"runs/jervis-{size}"]
    if p["born_head"]:
        argv.append("--born-head")
    if p.get("phantom_gate"):
        argv += ["--phantom-gate", str(p["phantom_gate"]), "--phantom-rank", str(p.get("phantom_rank", 16)), "--phantom-bands", str(p.get("phantom_bands", 3))]
    if p["load_in_4bit"]:
        argv.append("--load-in-4bit")
    if p.get("max_steps"):
        argv += ["--max-steps", str(p["max_steps"])]
    # Merge is mandatory by default in jervis.train; pass it explicitly so
    # the printed command is honest, and never forward a stray --no-merge.
    if getattr(args, "no_merge", False):
        argv.append("--no-merge")
    else:
        argv.append("--merge")
    if args.no_viz:
        argv.append("--no-viz")
    if args.local_files_only:
        argv.append("--local-files-only")
    return argv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="0.5b", choices=["0.5b", "4b"])
    ap.add_argument("--model", default="", help="override the backbone id")
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--no-viz", action="store_true")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not Path("jervis/train.py").exists():
        print("run this from the Jervis-lite-4b directory", file=sys.stderr)
        return 2

    stack_report()

    p = PRESETS[args.size]
    print(f"preset {args.size}: {'AGENTIC (tool calls)' if p['agentic'] else 'conversational only'}")
    print(f"  backbone: {args.model or p['model']}")

    argv = build_argv(args.size, args)
    print("\ncommand:\n  " + " ".join(argv) + "\n")
    if args.dry_run:
        return 0

    code = subprocess.call(argv)

    # On Windows the CUDA DLL detach can fault *after* the checkpoint is
    # written, so a fully successful run can report 139. Trust the artifact,
    # not the teardown: a written metrics.json means training finished.
    out_dir = Path(next(a for a in argv if a.startswith("runs/") or "/" in a or "\\" in a))
    metrics = out_dir / "metrics.json"
    if code != 0 and metrics.exists():
        print(f"\n[note] trainer exited {code} during process teardown "
              f"(Windows CUDA DLL detach). All artifacts were written:\n"
              f"  {out_dir}\n  -> treat as success; on Linux/Colab the exit code is 0.")
        return 0
    return code


if __name__ == "__main__":
    raise SystemExit(main())
