"""Generate both Colab notebooks from one spec.

Kept as a script so the notebooks are reproducible and diffable instead of JSON
blobs nobody can review. Run:  python colab/_build_notebook.py

The 0.5B and 4B notebooks share every cell that is not about the model, so the
two cannot drift apart the way hand-edited copies do. Anything that differs
(model id, data files, batch size, notes) lives in ``SPECS`` at the bottom.
"""

import json
import pathlib

CELLS = []


def md(text):
    CELLS.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(True),
    })


def code(text):
    CELLS.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(True),
    })


def fill(text, spec):
    """Substitute @TOKENS@ so no cell needs f-string brace escaping."""
    for key, value in spec.items():
        text = text.replace(f"@{key}@", str(value))
    return text.strip("\n")


def build(spec):
    global CELLS
    CELLS = []
    P = lambda text: fill(text, spec)

    md(P("""
# @TITLE@

**Flagship model of S.T.A.R.L.A.B xAI, created by Elbàlor.**

@PITCH@

- base: `@MODEL@`@MODEL_NOTE@
- stack: `qsa-attention` · `mirror-dimension` · `elbalor-neuron` · `necrograft` · `phantom-gate`, all from PyPI
- graft: NecroGraft on the projections + complex QSA + Elbàlor neuron on the top 4 layers + Born readout on the LM head + Phantom Gate memory branches (Vesper fast, Requiem slow, reversible forget) on the top 4 layers
- optimiser: AdamW + OneCycle, gradient reserve **off** (nothing to conserve during pretraining)

**What goes to Drive:** ONE merged model -- base + best-epoch graft folded
into a single weight set, with the Eternal KV diary, born head, complex
adapters, Phantom Gate sidecar and sensory SNN inside the same folder -- plus the neural maps
(`therma`, `causality`, `mirror_dimension`), the training curves, and
`metrics.json`. The run folder lives on Drive from the first write, so a
dropped runtime costs you nothing that was already saved.

@RUNTIME_NOTE@
"""))

    code("""
!nvidia-smi
import torch
print("torch      :", torch.__version__)
print("bf16       :", torch.cuda.is_bf16_supported())
print("device     :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
""")

    md("""
## 1. Mount Drive

Your data lives here, and the run's artifacts go back here.
""")

    code("""
from google.colab import drive
drive.mount("/content/drive")

from pathlib import Path

# Edit only if your folder is nested differently.
DRIVE_ROOT = Path("/content/drive/MyDrive")
print("Drive root:", DRIVE_ROOT, "exists:", DRIVE_ROOT.exists())
for child in sorted(DRIVE_ROOT.iterdir())[:20]:
    print("  ", child.name)
""")

    md(P("""
## 2. Install the stack

`necrograft>=0.2.4` / `qsa-attention>=0.3.9` / `elbalor-neuron>=0.2.15` /
`mirror-dimension>=0.3.3` / `phantom-gate>=1.1.0`: the graft is born on the base layer's device,
NecroMerge probes on the graft's own device/dtype (so a bf16 GPU merge no
longer dies on a CPU probe), the complex path keeps its imaginary part
through a dtype cast, and the Elbàlor core keeps the float32 state
`torch.complex` needs. The Eternal KV diary is wired into the complex
layers: every forward reads persistent memory and commits its KV write.

`phantom-gate` 1.1.0 is the fix: the Phantom memory band now uses the hybrid
split (2 decay bands + 1 unitary band). At 256-byte rows the hybrid beats
decay on next-token loss: val `2.0850` vs `2.2304` (300 steps, seed 0, exact
log, same stack). One seed, one run; the 4B run is the next check.

You do not need to remember those numbers — they are simply the latest.
"""))

    code("""
!pip install -q "transformers>=4.44,<5" "accelerate>=0.33" "peft>=0.11" safetensors bitsandbytes matplotlib
!pip install -q "qsa-attention>=0.3.9" "elbalor-neuron>=0.2.15" "mirror-dimension>=0.3.3" "necrograft>=0.2.4" "phantom-gate>=1.1.0"
!python -c "import qsa, elbalor, mirror_dimension, necrograft as n, phantom_gate as pg; print('qsa', qsa.__version__); print('elbalor', elbalor.__version__); print('mirror_dimension', mirror_dimension.__version__); print('necrograft', n.__version__); print('phantom_gate', pg.__version__)"
""")

    md("""
## 3. Get the code — no zip

The project folder itself is on your Drive, so it is **copied** here, not
unzipped. The copy skips `runs/`, `__pycache__`, `.git` and any `*.pt` /
`*.safetensors`, so a Drive folder holding old checkpoints does not drag them
onto the VM.

It finds the folder by looking for one that contains `jervis/train.py`.
""")

    code("""
import pathlib, shutil

candidates = [DRIVE_ROOT]
for depth in ("*", "*/*", "*/*/*"):
    candidates += [p for p in DRIVE_ROOT.glob(depth) if p.is_dir()]

project = next((p for p in candidates if (p / "jervis" / "train.py").exists()), None)
if project is None:
    print("Looked in:", *[str(c) for c in candidates[:15]], sep="\\n  ")
    raise SystemExit("project folder not found on Drive - put Jervis-lite-4b on Drive first")

DEST = pathlib.Path("/content/Jervis-lite-4b")
if DEST.exists():
    shutil.rmtree(DEST)
shutil.copytree(
    project, DEST, dirs_exist_ok=True,
    ignore=shutil.ignore_patterns("runs", "__pycache__", ".git", "*.pt", "*.safetensors"),
)
print("project :", project)
print("copied  :", DEST)
print("files   :", sum(1 for _ in DEST.rglob("*.py")), "python files")

%cd /content/Jervis-lite-4b
!ls
""")

    md(P("""
## 4. Prove the stack is the installed one

`--dry-run` prints every package's version **and `__file__`**, so you can see
they resolve to `site-packages` and not to the copied project folder.
"""))

    code(P("""
!python scripts/train_jervis.py @DRYRUN@
"""))

    code("""
!python scripts/selftest_arch.py
""")

    md(P("""
## 5. Find your data on Drive

@DATA_MD@
"""))

    code(P("""
import pathlib, shutil

FILES = [@DATA_FILES@]
dst = pathlib.Path("/content/data")
dst.mkdir(parents=True, exist_ok=True)

rows_total = 0
for name in FILES:
    cands = [DEST / "data" / name,
             DRIVE_ROOT / name,
             DRIVE_ROOT / "data" / name]
    cands += [p for d in ("*", "*/*", "*/*/*")
              for p in DRIVE_ROOT.glob(f"{d}/data/{name}")][:5]
    src = next((p for p in cands if p.exists()), None)
    if src is None:
        raise SystemExit(f"{name} not found on Drive - fix the path above")
    shutil.copy(src, dst / name)
    rows = sum(1 for ln in (dst / name).read_text(encoding="utf-8").splitlines() if ln.strip())
    rows_total += rows
    print(f"  {name:24s} {rows:5d} rows  <- {src}")

print("total rows:", rows_total)
assert rows_total > 8, "need more than 8 rows to hold out a validation split"
"""))

    md(P("""
## 5b. Free VM disk space

Training writes `best.pt`, the merged model and the 4-bit copy. This cell clears
pip cache, old temp files and cached models that are not Qwen, so the run does
not stop with "disk full". It also stops early if less than 12 GB is free.
"""))

    code(P("""
import pathlib, shutil, subprocess

before = shutil.disk_usage("/content").free / 1e9
subprocess.run("pip cache purge", shell=True)
for p in ("/root/.cache/pip", "/root/.cache/torch", "/tmp/*"):
    subprocess.run(f"rm -rf {p}", shell=True)
for old in pathlib.Path("/root/.cache/huggingface/hub").glob("models--*"):
    if "Qwen" not in old.name:
        shutil.rmtree(old, ignore_errors=True)
after = shutil.disk_usage("/content").free / 1e9
print(f"free disk: {before:.1f} GB -> {after:.1f} GB")
try:
    drive_free = shutil.disk_usage(DRIVE_ROOT).free / 1e9
    print(f"free Drive: {drive_free:.1f} GB (4B merged + merged-quant + best.pt needs about 16 GB)")
except Exception as e:
    print("could not read Drive free space:", e)
if after < 12:
    raise SystemExit("less than 12 GB free on the VM disk - free space before training")
"""))

    md(P("""
## 6. Train

@TRAIN_MD@

Only the held-out split decides what is "best", so `best.pt` is written **only
when validation loss improves** -- typically a handful of times per run, not
once per epoch.

**Merge is mandatory and on by default:** after the last epoch the trainer
restores the best-epoch weights and folds the graft into ONE merged model
in `$RUN/merged` -- base + best graft, Eternal KV diary persisted inside,
sensory SNN trained in this same run -- then reloads it through HFBrain
and proves multi-turn chat before exiting. The run folder already lives
on Drive, so every write is durable from the first byte.
"""))

    code(P("""
RUN = "@RUN@"
import pathlib, shutil
# Clean start: remove the previous run on Drive so only this run's files remain.
_old = pathlib.Path(RUN)
if _old.exists():
    shutil.rmtree(_old)
    print("cleared previous run:", _old)
pathlib.Path(RUN).mkdir(parents=True, exist_ok=True)

!python -u -m jervis.train @TRAIN_ARGS@ --merge --snn --no-bundle --out $RUN 2>&1 | tee @LOG@
"""))

    md("""
## 7. Check it actually learned

`loss_after` must be **below** `loss_before`, and `best_val` should be below the
first epoch's validation loss. If not, stop here rather than shipping weights.
""")

    code("""
import json, pathlib
m = json.loads(pathlib.Path(RUN, "metrics.json").read_text())
print(f"eval before : {m['loss_before']:.4f}")
print(f"eval after  : {m['loss_after']:.4f}   delta {m['loss_after']-m['loss_before']:+.4f}")
print(f"best val    : {m['best_val']}  (epoch {m['best_epoch']})")
print(f"split       : {m['eval_split']}")
print(f"merged from : epoch {m.get('merged_from_epoch')}  -> {m.get('merged_dir')}")
print(f"eternal kv  : {m.get('eternal_kv_sizes')} entries/layer")
print(f"chat proof  : {m.get('chat_proof')}  (reload + multi-turn, in-trainer)")
print()
for h in m["history"]:
    print(f"  epoch {h['epoch']:2d}  loss {h['loss']:.4f}  val {h.get('val')}")
""")

    if spec.get("AGENT_MD"):
        md(P("@AGENT_MD@"))
        code(AGENT_LOOP_CELL)

    if spec.get("GRPO_MD"):
        md(P("@GRPO_MD@"))
        code(GRPO_CELL)

    md("""
## 8. Render the neural maps and curves

`dashboard` draws whatever the run can support: the Elbàlor thermal wall, the
causal wiring, the mirror-dimension KV map, and the 2×2 training curves.
""")

    code("""
import shutil
!python -m jervis.viz --run $RUN
print()
for p in sorted(pathlib.Path(RUN, "viz").glob("*.png")):
    print(f"  {p.name:22s} {p.stat().st_size/1024:8.1f} KB")
""")

    md("""
## 8b. Save everything this run made (on Drive, already)

Nothing to copy: the run folder is on Drive from the first write. This
prints the full inventory -- weights, sidecars, logs, metrics and figures
-- so you can see exactly what to keep before you close the runtime.
""")

    code(P("""
import pathlib
run = pathlib.Path(RUN)
for p in sorted(run.rglob("*")):
    if p.is_file():
        print(f"  {p.relative_to(run)!s:55s} {p.stat().st_size/1e6:8.2f} MB")
print(f"\\nTotal in {run}: {sum(f.stat().st_size for f in run.rglob('*') if f.is_file())/1e6:.1f} MB")
print("Keep: best.pt + graft.pt (for more fine-tuning), merged-quant/ (run this), merged/ (full precision), metrics.json, train.log")
"""))

    md("""
## 9. Verify the merged model on Drive (it trained there)

The run folder already IS on Drive, so there is no copy step to lose things
in. This cell verifies the ONE merged model is complete -- plain weights
plus born head, complex adapters, Eternal KV diary and sensory SNN, all
inside `merged/` -- and prints sizes so a silent multi-GB surprise is
visible. `best.pt` stays beside it as the training artifact; the merged
folder is the deliverable.
""")

    code(P("""
import pathlib

run = pathlib.Path(RUN)
for sub in ("merged", "merged-quant"):
    folder = run / sub
    print(f"== {sub}/")
    if not folder.exists():
        print("  MISSING")
        continue
    for name in ["config.json", "born_head.pt", "complex_graft.pt", "phantom_gate.pt", "sensory.pt", "model_card.md"]:
        p = folder / name
        print(f"  {name:22s} {p.stat().st_size/1e6:7.1f} MB" if p.exists() else f"  {name:22s} MISSING")
    kv = folder / "eternal_kv"
    if kv.exists():
        print(f"  eternal_kv             {len(list(kv.glob('layer*.safetensors')))} diary files, {sum(f.stat().st_size for f in kv.glob('*'))/1e6:.1f} MB")
    else:
        print("  eternal_kv             MISSING")
    print(f"  shards                 {len(list(folder.glob('*.safetensors')))} files, {sum(f.stat().st_size for f in folder.glob('*.safetensors'))/1e9:.2f} GB")

assert (run / "merged" / "config.json").exists(), "merged/ missing -- training did not merge; check train.log"
assert (run / "merged-quant" / "config.json").exists(), "merged-quant/ missing -- check [quantize] in train.log"

for name in ["best.pt", "metrics.json"]:
    p = run / name
    if p.exists():
        print(f"  {name:26s} {p.stat().st_size/1e6:7.1f} MB")
print("\\nRun folder (on Drive):", run)
print("total:", f"{sum(f.stat().st_size for f in run.rglob('*') if f.is_file())/1e6:.1f} MB")
print("copy this whole merged/ folder anywhere to talk to the model")
"""))

    md("""
## 10. Look at the run

Displayed inline so you can judge it without downloading anything.
""")

    code("""
from IPython.display import Image, display
for name in ["training.png", "therma.png", "causality.png", "mirror_dimension.png"]:
    p = pathlib.Path(RUN, "viz", name)
    if p.exists():
        print(name)
        display(Image(filename=str(p), width=760))
""")

    md(P("""
## 11. The merged model -- one model, already produced

Merging happens in the training process that holds the **trained** weights
(it is mandatory and on by default; `--no-merge` exists only for debugging).
Step 6 already passed `--merge`, so `merged/` is on Drive: base + best-epoch
graft folded into one weight set, roughly @MERGE_SIZE@, with
`complex_graft.pt`, `born_head.pt`, `phantom_gate.pt`, `eternal_kv/` and `sensory.pt` inside
the same folder. Load it once with HFBrain (or plain
`AutoModelForCausalLM.from_pretrained` for the weights alone) and talk.
"""))

    md("""
## Meanwhile -- the SNN trains inside this run

No second process: the Whisper sensory encoder trains **inside** the same
trainer (a few self-supervised steps per epoch, logged as `[snn]` lines),
and its state ships inside `merged/sensory.pt`. HFBrain loads it and the
eyes see through the trained encoder. `scripts/train_snn.py` remains as a
standalone utility for camera experimentation, but nothing here needs it.
""")

    md(P("""
## 12. Talk to it

The trainer already reloaded `merged/` and proved multi-turn chat (`[chat]`
lines + `chat_proof` in metrics). Now run it yourself: first the scripted
3-turn smoke (a name introduced in turn 2 must be carried to turn 3), then
uncomment the REPL line for a real multi-turn conversation -- just like
any other chat LLM, except every turn commits to the persistent Eternal
KV diary stored in the folder.
"""))

    code(P("""
!python -u -m jervis.chat --model $RUN/merged-quant --smoke
# Real conversation on the 4-bit merged model (uncomment, then run the cell):
# !python -u -m jervis.chat --model $RUN/merged-quant
# Full-precision smoke (comment out the line below if Drive or RAM is tight):
# !python -u -m jervis.chat --model $RUN/merged --smoke
"""))

    md(P("""
## 13. Make the deployable folder (quantized, offline, NO ZIP)

The shipped artifact is a plain folder anyone can take and run: `model/`
(the ONE merged model) + bundled loader code + `run.py` +
`requirements.txt`. No zip, no Hub, no Colab needed to *use* it -- the
recipient just runs `pip install -r requirements.txt && python run.py`.
Training now runs with `--no-bundle` so it does not write two extra
multi-GB copies on Drive. Run this cell only when you want the deploy
folders: it rebuilds `dist/@EXPORT_NAME@/` and `dist/@EXPORT_NAME@-4bit/`
from the existing `merged/` (needs about 14 GB of free Drive space).
"""))

    code(P("""
# Clean + quantize + build the self-contained deploy FOLDER (never zipped).
# (Idempotent: an already-clean folder is reported, not re-broken.)
!python -u scripts/clean_merged.py --src $RUN/merged
!python -u scripts/make_bundle.py --src $RUN/merged --quantize --out $RUN/dist
!ls -lh $RUN/dist/
print()
print("Share the FOLDER dist/@EXPORT_NAME@/ (full precision) or")
print("dist/@EXPORT_NAME@-4bit/ (deployable anywhere) -- NO ZIP:")
print("  cd <folder> && pip install -r requirements.txt && python run.py")
print("  (fully offline: no Hub, no Colab, no base-model download)")
"""))

    nb = {
        "cells": CELLS,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    path = pathlib.Path(__file__).with_name(spec["file"])
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", path.name, "cells:", len(CELLS))


# Shared by both notebooks so the agent-loop proof cannot drift between them.
# Cell 7b in both: after the "did it learn" check, before rendering/export.
AGENT_LOOP_CELL = """\
import json
from jervis.agent import build_tools, parse_action

tools = build_tools(workspace="/content/agent_ws")
print("tools:", json.dumps(tools.describe(), indent=None)[:300])

result = tools.call("calc", {"expr": "23*19"})
print("calc  :", result)
assert result["ok"] and "437" in str(result.get("result")), "calc tool is broken"

action = parse_action('{"action": "tool", "tool": "calc", "args": {"expr": "2+2"}}')
print("parsed:", action)
assert action and action["tool"] == "calc", "the routing envelope does not parse"

plain = parse_action("I am Jervis, and I am listening.")
assert plain is None, "a plain reply must not be read as a tool call"
print("OK: tool registry, envelope parsing and plain-reply detection all work")"""


GRPO_CELL = """\
# 1. Rule-reward smoke: no model loaded, just proves the scorer and data file.
!python scripts/train_grpo_think.py --dry-run --data /content/data/jervis_grpo.jsonl

# 2. Group sampling on the 4-bit merged model. A small measured pass first.
!python -u scripts/train_grpo_think.py --model $RUN/merged-quant \\
    --data /content/data/jervis_grpo.jsonl --limit 15 --group 4 \\
    --out $RUN/grpo_winners.jsonl

# 3. Full pass (all prompts in the file) -- uncomment when the small pass looks right:
# !python -u scripts/train_grpo_think.py --model $RUN/merged-quant --data /content/data/jervis_grpo.jsonl --limit 0 --group 4 --out $RUN/grpo_winners.jsonl

import json, pathlib
wp = pathlib.Path(RUN, "grpo_winners.jsonl")
if wp.exists():
    ws = [json.loads(l) for l in wp.read_text(encoding="utf-8").splitlines() if l.strip()]
    print("winners:", len(ws))
    for w in ws[:5]:
        print(f"  {w['id']}  reward {w['reward']}  mode {w['mode']}  {w['messages'][-1]['content'][:90]}")
"""


CONVERSATIONAL = {
    "file": "JERVIS_LITE_0.5B.ipynb",
    "TITLE": "JERVIS-LITE 0.5B — conversational training",
    "PITCH": (
        "This notebook trains the **0.5B conversational model** end to end on\n"
        "Colab and keeps only what is worth keeping on your Drive."
    ),
    "MODEL": "Qwen/Qwen2.5-0.5B-Instruct",
    "MODEL_NOTE": " — it **talks**; no tool calls, no agent loop",
    "RUNTIME_NOTE": "Runtime → Change runtime type → **T4 GPU** is enough.",
    "DRYRUN": "--size 0.5b --dry-run",
    "DATA_MD": (
        "The trainer takes any JSONL of "
        '`{"messages": [{"role": ..., "content": ...}]}`.\n'
        "This cell locates `jervis_sft_0.5b.jsonl` on the mounted Drive and copies it to\n"
        "the VM, so a Drive hiccup cannot abort a 40-minute run.\n\n"
        "That is the 0.5B persona variant (built by `scripts/make_sft_0p5b.py`): same 337 "
        "conversations, but the system prompt and the 22 size/identity answers say half a "
        "billion parameters. Train on the canonical `jervis_sft.jsonl` here and the small "
        "model learns to claim it is 4B."
    ),
    "DATA_FILES": '"jervis_sft_0.5b.jsonl"',
    "RUN": "/content/drive/MyDrive/jervis-runs/jervis-0.5b",
    "LOG": "/content/train_0.5b.log",
    "TRAIN_MD": "Expect roughly 1-2 s per optimizer step on a T4 for 0.5B.",
    "TRAIN_ARGS": """\
        --model Qwen/Qwen2.5-0.5B-Instruct --data /content/data/jervis_sft_0.5b.jsonl --epochs 12 --lr 5e-4 --batch 4 --grad-accum 4 --expansion-dim 128 --variant learned --complex-graft 4 --born-head --phantom-gate 4 --phantom-rank 16 --phantom-bands 3 --max-len 512 --val-frac 0.15 --quantize """,
    "EXPORT_NAME": "jervis-0.5b",
    "MERGE_SIZE": "~1 GB",
    "HUB_REPO": "jervis-lite-0.5b",
    "AGENT_MD": """
## 7b. Prove the agent loop runs

This 0.5B model only talks -- it was not trained to emit tool calls -- but the
same `jervis.agent` code ships with both models, so check it here too. No
weights needed: this catches a broken tool registry before it costs you a
merge-and-reload cycle later.
""",
}

AGENTIC = {
    "file": "JERVIS_LITE_4B.ipynb",
    "TITLE": "JERVIS-LITE 4B — agentic training",
    "PITCH": (
        "This notebook trains the **4B agentic model** end to end on Colab and\n"
        "keeps only what is worth keeping on your Drive.\n\n"
        "Agentic means it decides per turn whether to reply in speech, explain,\n"
        "think first, or emit one JSON action: call a tool (`calc`, `time`,\n"
        "`eyes`, `remember` with a tag, `recall`, `read_file`, `write_file`,\n"
        "`web_search`, `web_open`), run `do_test` / `counterfactual` /\n"
        "`rollback` / `memory_lookup` / `snn_check`, or a short `plan` of steps.\n"
        "Every turn is logged to `runs/brain_log.jsonl`.\n\n"
        "Three data files: `jervis_sft.jsonl` (voice, explanations, plans, wit),\n"
        "`routing_sft.jsonl` (when to act and when to just speak) and\n"
        "`jervis_grpo.jsonl` (prompts + rule checks for the GRPO pass)."
    ),
    "MODEL": "Qwen/Qwen3-4B-Instruct-2507",
    "MODEL_NOTE": ", kept in bf16 — **not** 4-bit",
    "RUNTIME_NOTE": (
        "Runtime → Change runtime type → **T4 GPU** works at batch 1 with\n"
        "gradient checkpointing. An **A100** makes this comfortable; if a T4 runs\n"
        "out of memory, lower `--max-len` to 512 before anything else.\n\n"
        "**Why not 4-bit:** `--load-in-4bit` exists and the preset defaults to it,\n"
        "but the NecroGraft wraps `nn.Linear` and copies its weights — quantized\n"
        "layers do not survive that copy, so the graft would silently do nothing.\n"
        "This notebook therefore passes `--no-4bit` and trains in bf16, which is\n"
        "the path that has been verified."
    ),
    "DRYRUN": "--size 4b --no-4bit --dry-run",
    "DATA_MD": (
        "Three files: `jervis_sft.jsonl` for voice (thinking, explanations, plans,\n"
        "wit), `routing_sft.jsonl` for the action decisions, and\n"
        "`jervis_grpo.jsonl` for the GRPO pass after SFT. All are copied to the\n"
        "VM and their row counts print here, so a truncated upload is visible\n"
        "before you pay for the epochs."
    ),
    "DATA_FILES": '"jervis_sft.jsonl", "routing_sft.jsonl", "jervis_grpo.jsonl"',
    "RUN": "/content/drive/MyDrive/jervis-runs/jervis-4b",
    "LOG": "/content/train_4b.log",
    "TRAIN_MD": (
        "Ten epochs on the bigger multi-turn data set (about 950 rows plus\n"
        "routing rows). `best.pt` follows validation loss, so a late epoch\n"
        "cannot hurt the shipped copy. 4B overfits\n"
        "quickly, so `best.pt` follows validation loss and is kept on Drive for\n"
        "more fine-tuning later. `--no-bundle` skips the two giant bundle copies\n"
        "(saves about 14 GB); `--merge` and `--quantize` still write `merged/`\n"
        "and `merged-quant/` in the same run. Expect roughly 3-5 s per optimizer\n"
        "step on a T4, so a few tens of minutes, not hours."
    ),
    "TRAIN_ARGS": """\
    --model Qwen/Qwen3-4B-Instruct-2507  --data /content/data/jervis_sft.jsonl  --extra-data /content/data/routing_sft.jsonl  --epochs 10 --lr 2e-4 --batch 1 --grad-accum 16  --expansion-dim 128 --variant learned  --complex-graft 4 --born-head --phantom-gate 4 --phantom-rank 16 --phantom-bands 3 --max-len 512 --memory-window 256 --val-frac 0.15 --quantize """,
    "EXPORT_NAME": "jervis-4b",
    "MERGE_SIZE": "~8 GB",
    "HUB_REPO": "jervis-lite-4b",
    "AGENT_MD": """
## 7b. Prove the agent loop runs

Training teaches the model to *emit* the envelope; this checks the code that
*executes* it. No weights needed, so it catches a broken tool registry before
you discover it after a merge.
""",
    "GRPO_MD": """
## 7c. GRPO pass (rule reward on jervis_grpo.jsonl)

This is the group-sampling step on the SFT model. For each prompt in
`jervis_grpo.jsonl` the agent runs a group of attempts, `score_grpo` scores
each one by rule (right decision, right tool and args, right answer,
honesty, short spoken style), group-relative advantages are computed and the
positive-advantage attempts are saved as SFT rows in
`$RUN/grpo_winners.jsonl`. Nothing here is guessed: rewards are measured from
the runs. Start with the small 15-prompt pass, read the rewards, then run the
full file.
""",
}


if __name__ == "__main__":
    build(CONVERSATIONAL)
    build(AGENTIC)
