"""Generate Kaggle notebooks for Jervis-lite.

Run:  python kaggle/_build_notebook.py

Kaggle differs from Colab: no Drive mount, repo is cloned from GitHub,
data ships inside the repo, and outputs go to /kaggle/working.
"""

import json
import pathlib

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    CELLS.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.strip("\n").splitlines(True)})


def build(spec):
    global CELLS
    CELLS = []

    md(f"""# {spec['title']}

**Flagship model of S.T.A.R.L.A.B xAI, created by Elbàlor.**

- base: `{spec['model']}`
- stack: qsa-attention · mirror-dimension · elbalor-neuron · necrograft · phantom-gate
- runs on Kaggle GPU. Outputs go to /kaggle/working.

**Before you run:** set REPO_URL below to your GitHub repo.
""")

    code("""!nvidia-smi
import torch
print("torch  :", torch.__version__)
print("bf16   :", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)
print("device :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")""")

    code("""# Edit this to your repo URL.
REPO_URL = "https://github.com/ElBalor/Jervis-lite-4b.git"
REPO_DIR = "/kaggle/working/Jervis-lite-4b"

import os, shutil, subprocess
if os.path.exists(REPO_DIR):
    shutil.rmtree(REPO_DIR)
subprocess.run(["git", "clone", REPO_URL, REPO_DIR], check=True)
os.chdir(REPO_DIR)
print("cwd:", os.getcwd())
!ls""")

    code("""!pip install -q "transformers>=4.44,<5" "accelerate>=0.33" "peft>=0.11" safetensors bitsandbytes matplotlib
!pip install -q "qsa-attention>=0.3.9" "elbalor-neuron>=0.2.16" "mirror-dimension>=0.3.3" "necrograft>=0.2.4" "phantom-gate>=1.1.0"
!python -c "import qsa, elbalor, mirror_dimension, necrograft as n, phantom_gate as pg; print('ok', elbalor.__version__, pg.__version__)" """)

    code(f"""RUN = "/kaggle/working/jervis-run"
import pathlib, shutil
if pathlib.Path(RUN).exists():
    shutil.rmtree(RUN)
pathlib.Path(RUN).mkdir(parents=True, exist_ok=True)
print("run dir:", RUN)""")

    code(f"""!python -u -m jervis.train {spec['train_args']} --merge --snn --no-bundle --out /kaggle/working/jervis-run 2>&1 | tail -40""")

    code("""import json, pathlib
m = json.loads(pathlib.Path("/kaggle/working/jervis-run/metrics.json").read_text())
print("before:", m['loss_before'], "after:", m['loss_after'], "best_val:", m['best_val'])
print("chat_proof:", m.get('chat_proof'))
print("archd saved:", pathlib.Path("/kaggle/working/jervis-run/merged/archd_branch.pt").exists())""")

    code("""# GRPO smoke (no model needed)
!python scripts/train_grpo_think.py --dry-run --data /kaggle/working/Jervis-lite-4b/data/jervis_grpo.jsonl""")
    code("""# Graft-only distill (causal memory as free side-effect state, no OOM)
!python scripts/train_graft_distill.py --model /kaggle/working/jervis-run/merged --data /kaggle/working/Jervis-lite-4b/data/jervis_grpo_human.jsonl --group 3 --out /kaggle/working/jervis-distill 2>&1 | tail -40""")
    code("""# GRPO on the merged model (run after training finishes)
!python scripts/train_grpo_think.py --model /kaggle/working/jervis-run/merged --data /kaggle/working/Jervis-lite-4b/data/jervis_grpo.jsonl --limit 30 --group 4 --out /kaggle/working/grpo_winners.jsonl""")

    nb = {"cells": CELLS, "metadata": {"accelerator": "GPU", "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
    path = pathlib.Path(__file__).with_name(spec["file"])
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", path.name, "cells:", len(CELLS))


SPECS = [
    {"file": "JERVIS_LITE_4B_KAGGLE.ipynb", "title": "JERVIS-LITE 4B — Kaggle agentic training", "model": "Qwen/Qwen3-VL-4B-Instruct", "train_args": "--model Qwen/Qwen3-VL-4B-Instruct --data /kaggle/working/Jervis-lite-4b/data/jervis_sft.jsonl --extra-data /kaggle/working/Jervis-lite-4b/data/routing_sft.jsonl --epochs 1 --lr 2e-4 --batch 1 --grad-accum 6 --expansion-dim 128 --variant learned --complex-graft 4 --born-head --phantom-gate 4 --phantom-rank 16 --phantom-bands 3 --max-len 512 --memory-window 384 --val-frac 0.15 --quantize --archd 4 --eternal-kv 65536 --multi-gpu --merge --snn --no-bundle --grpo"},
    {"file": "JERVIS_LITE_0.5B_KAGGLE.ipynb", "title": "JERVIS-LITE 0.5B — Kaggle conversational training", "model": "Qwen/Qwen2.5-0.5B-Instruct", "train_args": "--model Qwen/Qwen2.5-0.5B-Instruct --data /kaggle/working/Jervis-lite-4b/data/jervis_sft.jsonl --epochs 12 --lr 5e-4 --batch 4 --grad-accum 4 --expansion-dim 128 --variant learned --complex-graft 4 --born-head --phantom-gate 4 --phantom-rank 16 --phantom-bands 3 --max-len 512 --val-frac 0.15 --quantize"},
]


if __name__ == "__main__":
    for s in SPECS:
        build(s)
