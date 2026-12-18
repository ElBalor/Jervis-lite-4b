# Jervis Architecture — Full Breakdown

**Status: advanced and future-facing. Verified against this codebase and the installed packages on 14 Dec 2026.**

Every part below is wired in code today. Each part says what it is, where it lives, what it does, and which pip package installs it. Nothing is set by hand and nothing is imported from a sibling folder.

---

## 1. The full picture (one read)

Jervis is one general-purpose model with two lanes that never mix.

| Lane | Job | Backbone id (one place, `jervis/brain.py`) |
|---|---|---|
| **0.5B** | pure conversation | 0.5B Qwen-family instruct backbone |
| **4B (flagship)** | conversation + agent tools | `Qwen/Qwen3-4B-Instruct-2507` |

Both lanes share the same Elbàlor stack, the same persona, the same think-before-reply habit, and the same merged-folder format. The 4B is the flagship. The 0.5B is the small lane.

**How one turn works**

1. The user speaks or types.
2. The brain picks a backend (`auto` = HF when weights exist, retrieval otherwise, and it says which it picked).
3. The model **thinks first** inside a hidden reasoning block on every turn: name the question kind, gather only true facts, pick the path (number steps / operation first / weigh claims / refusal check first), check the identity rules. Two to five short lines. Skipped only when told not to think, or on a greeting.
4. The spoken reply is clean and short. The thinking goes to the screen only (`thinking:` line in the CLI, `thinking` field in `POST /api/chat`). The voice never speaks reasoning — the speech layer strips it again defensively.
5. Memory is written: Eternal KV diary entries, and the Phantom Gate branches update per step.
6. The persona sanitizer runs last. It strips leaked think tags and guards identity and provenance.

---

## 2. The stack, part by part

### 2.1 Backbone (frozen, kept intact)

- A standard HF decoder (`model.layers`, `lm_head`). Any such decoder works.
- **The whole transformer stays intact.** Every mechanism below is additive. Default behaviour with the additions switched off is bit-identical to the base model.
- Training reads the backbone id from `BACKBONE_ID` in `jervis/brain.py`, the same place inference reads it, so a checkpoint can never be trained on one base and served on another.
- Generation still runs through the backbone's normal KV cache for the live turn.

### 2.2 QSA — Quantum Self Attention (`qsa-attention` ≥ 0.3.7)

- Queries and keys are **complex vectors on a unit sphere**.
- The score is the squared magnitude `|<q|k>|²` (the Born rule), not a softmax.
- A global phase cannot change that score, so state can superpose instead of collapsing. Opposite phases can cancel — softmax can only add. This is the load-bearing difference.
- Complex GQA shares KV heads across query groups (notebook runs use 4 KV heads). With no diary attached, behaviour is bit-identical to before (`qsa-attention >= 0.3.5`).
- The `memory=` path is additive: grafted layers read their Eternal KV diary and commit each step's raw KV.

### 2.3 Two phase axes + complex RMS norm (`qsa-attention`, `elbalor-neuron`)

- **Tag phase** = where/when an entry sits. **Resonance phase** = what it resonates with.
- Keys carry both. **Values carry the tag only**, so the payload always de-rotates correctly.
- One joint RMS over the real and imaginary streams with a complex gain. Rotations commute with it, so the sphere survives normalisation.

### 2.4 Elbàlor neuron + causal rungs (`elbalor-neuron` ≥ 0.2.6)

- Complex metabolic activation (`Φ` = normal CDF, Wirtinger backward).
- **ALS complex activation**: adaptive leaky spiking on `|z|`, phase-preserving. Sparsity is learned per channel, not scheduled.
- Three causal matrices, kept separate by spec: `C_obs`, `C_do`, `C_struct`.
- **Pearl's ladder**: rung 1 association `P(j|i)`, rung 2 intervention `P(j|do(i))`, rung 3 counterfactual (abduct `U = y − f_obs`, act, predict `f_do + U`).
- States that stay separate by the standing spec: `gradient_reserve`, `phase_mem`, `thermal_state`, `C_obs`/`C_do`/`C_struct`. Never collapsed into one another.
- Training protocol (spec §4): AdamW for pretraining, SGD (momentum 0.9) for continual learning. Two regimes, never one shared optimizer.

### 2.5 Eternal-RoPE + Eternal KV diary (`mirror-dimension` ≥ 0.3.3)

- Each memory is written once under its own **tag rotation**; lookup is the conjugate rotation `R_−φ = R_φᴴ`, so recovery is exact and storage order is irrelevant (shuffle the store, same reads).
- One diary per grafted layer, persisted inside the model folder (`eternal_kv/layerNN.safetensors`), committed on every forward in training and inference alike, and written back on exit/every turn. Memory survives restart by construction.
- `HFBrain` logs `[memory] eternal KV loaded: N entries` on load. A reloaded diary is given headroom (`max_entries=65536`) so appending never evicts on reload.
- **Versus the standard KV cache**: the backbone cache holds one live turn and dies with the process. The diary is address-by-tag, order-free, bounded by volume per layer (default 65,536), and only the live read is bounded — archived entries stay on disk, tag-recoverable.
- **Honest scope**: today the diary augments the complex grafted layers; it does not yet replace the backbone cache. Server chat history is still single-session. Full replacement is the named next step.

### 2.6 NecroGraft + NecroMerge (`necrograft` ≥ 0.2.4)

- **NecroGraft**: the backbone stays frozen. Zero-initialised full-rank expansions attach to the upper layers. Step 0 is exactly the base model. Only the new tensors train.
- **NecroMerge**: additive folds by exact weight algebra; concat folds bit-exactly through materialised columns. Merging is mandatory and on by default: the trainer restores the best validated epoch, folds it into plain weights, and writes the single `merged/` folder.
- The `merged/` folder is the model: folded weights + `born_head.pt` + `complex_graft.pt` + `eternal_kv/` + `sensory.pt` + `phantom_gate.pt` (when enabled) + `jervis_identity.json`.

### 2.7 Born head (`jervis/born.py`, ships with the model)

- A log-nonlinearity cannot fold into a linear head, so the Born readout travels beside the weights as `born_head.pt` and is re-attached on load.

### 2.8 Whisper SNN sensory encoder (`jervis/snn.py`, `jervis/sensory.py`)

- Event-driven spikes trained by surrogate gradient, inside the same run (few self-supervised steps per epoch, `[snn]` log lines), shipped as `merged/sensory.pt`.
- **Honest seam**: the encoder is trained and persisted, but its descriptors do not yet condition LM logits. That wiring is the named next step, not a claim made here.

### 2.9 Phantom Gate memory (`phantom-gate` ≥ 1.1.0, graft in `jervis/phantom_graft.py`)

- A complex delta-rule memory whose forget step is a **rotation** (`|R| = 1`), not a decay. Two gates: **VesperGate** (fast) and **RequiemGate** (slow, exact log); `PairGate` reads Requiem first.
- `--phantom-gate N` adds one branch to each of the top N layers. Additive, starts near-invisible, defaults `unit_band=True` + `read_weight=True`. The sidecar `phantom_gate.pt` travels inside `merged/` and is re-attached by `HFBrain` on load. Zero means off; a run without the flag is unchanged.
- **Measured, honestly**: exact recall 0.0 error to 50k facts; cold reload 0.0; retention rotation 1.000000 at 5,000 steps vs decay 0.9 at 1.6e−229; ~21–22× speedup; 256 B/fact. Loss (v1.1.0): at 64-byte rows decay still leads by 0.025 (`2.2405` vs `2.2654`); at 256-byte rows the hybrid beats decay: val `2.0850` vs `2.2304` (300 steps, seed 0, exact log, same stack). One seed, one run; seed 1 and the 4B run are the next checks.
- Train in bf16, never 4-bit: the graft copies `nn.Linear` weights and quantized layers do not survive that copy. Quantize only the finished deploy copy (`--quantize`).

### 2.10 Eyes (`jervis/eyes.py`)

- A continuous frame-delta SNN stream (~1.4 fps from the page, or a local `cv2` camera thread), not one screenshot per question.
- It reports what it measures (motion energy, brightness, frames seen, frame age) and **refuses to name faces**.

### 2.11 Agent loop + routing data (4B lane, `--agentic`)

- Tool/think/reply loop: JSON tool/think envelopes and `<think>` blocks parsed by `jervis/agent.py`.
- Routing data lives in `jervis/dataset_routing.py` → `data/routing_sft.jsonl` (30 rows).
- The 4B serves agentic; the 0.5B stays purely conversational. Lanes never mix.

### 2.12 Voice (`jervis/sts.py`, `jervis/server.py`)

- Browser `SpeechRecognition` + `speechSynthesis` (Chrome neural voices, no keys, nothing leaves the machine).
- Barge-in stops speech. `[laughs]` becomes a short laugh with a pitch lift. Markdown, abbreviations and `%` expand before speech. Joke / refuse / technical registers get different rate and pitch.
- Thinking is stripped from speech twice (persona sanitize + a defensive strip in `speakable`). The voice never speaks reasoning.
- Optional: `edge-tts` for `POST /api/tts` (501 without it). Nothing else breaks.

### 2.13 Persona, identity, guardrails (`jervis/persona.py`, `jervis/brain.py`)

- **Jervis-lite 4B**, four billion parameters, general-purpose flagship of **S.T.A.R.L.A.B xAI**, created by **Heylel Yaka** (Elbàlor, The Digital Necromancer). She knows the pretrained knowledge of a 4B model and can do what such a model does; she is not presented as someone else's product.
- When-to-say rules: identity facts come up when asked, never volunteered to strangers; provenance stays lab-internal; refusals stay short and firm.
- Guardrails run first in the weightless brain (jailbreak refusal before retrieval), and the sanitizer runs on the HF path too: a fine-tune teaches identity, it does not guarantee it under pressure.
- Two backends, one persona: `retrieval` (no weights, grounded answerer over the data + architecture fact base, used until a merged folder exists) and `hf` (the shipped artifact). `/api/health` says which one is answering. It never silently claims to be the 4B while retrieving.

---

## 3. Install list — pip only, nothing set by hand

**One command installs the whole architecture.** Every package comes from PyPI. Nothing is imported from a sibling folder and nothing is configured manually.

```bash
pip install "transformers>=4.44,<5" torch numpy pillow safetensors \
  "qsa-attention>=0.3.7" "elbalor-neuron>=0.2.6" "mirror-dimension>=0.3.3" \
  "necrograft>=0.2.4" "phantom-gate>=1.1.0"
```

| Package | Floor | Role in this architecture |
|---|---|---|
| `qsa-attention` | ≥0.3.7 | QSA complex attention, GQA, Born readout, memory block |
| `elbalor-neuron` | ≥0.2.6 | Elbàlor neuron, ALS activation, causal rungs (`C_obs`/`C_do`/`C_struct`) |
| `mirror-dimension` | ≥0.3.3 | Eternal KV diary, tag-native phase RoPE, layered memory |
| `necrograft` | ≥0.2.4 | NecroGraft grow, NecroMerge folds (exact algebra) |
| `phantom-gate` | ≥1.1.0 | Vesper/Requiem rotation memory branches |
| `torch` | — | tensors, training, inference |
| `transformers` | ≥4.44,<5 | backbone load/generate (pinned: 5.x breaks the training path) |
| `numpy` | — | eyes/SNN arrays |
| `pillow` | — | image frames |
| `safetensors` | — | diary and weight storage |

Training-only extras (also pip): `peft`, `accelerate`, `datasets`, `matplotlib` (plots), `bitsandbytes` (4-bit deploy copy only).

Optional: `edge-tts` (server voice), `opencv-python` (`cv2` local camera), `faster-whisper` (better ASR). The demo runs without them.

**Verified on this machine (16 Dec 2026):** `qsa-attention 0.3.7`, `elbalor-neuron 0.2.12` (state buffers pinned to float32 under half precision), `mirror-dimension 0.3.3`, `necrograft 0.2.4`, `phantom-gate 1.1.0` (installed from PyPI), `torch 2.8.0+cu126`, `transformers 4.57.6`, `numpy 2.4.4`, `pillow 11.3.0`, `safetensors 0.8.0`, `accelerate 1.14.0`, `peft 0.19.1`, `datasets 5.0.0`.

The deploy bundle writes this same list into its own `requirements.txt` (`jervis/bundle.py`, `REQUIREMENTS`), so a recipient runs one command and talks:

```bash
cd jervis-lite-4b-4bit
pip install -r requirements.txt   # one time, all from PyPI
python run.py                      # fully offline from here
```

`pyproject.toml` carries the same floors: `pip install .` in a checkout, or `pip install phantom-gate qsa-attention elbalor-neuron mirror-dimension necrograft` on Colab. The Colab notebooks install the identical list. One source of truth, three doors, nothing set by hand.

---

## 4. Data and training, in brief

- **Core pairs**: `jervis/dataset.py` — 117 pairs, incl. 15 identity and 14 thinking rows. Thinking rows teach: name the question kind, gather true facts, pick the path, check identity, answer short. Six of them are plain questions (numbers, a choice, a plan, a refusal, a fact-with-cause), so she thinks without being told.
- **Shipped SFT data**: `data/jervis_sft.jsonl` and `data/jervis_sft_0.5b.jsonl` — 354 rows each, one system prompt, synced from the core pairs.
- **Train**: `python scripts/train_jervis.py --size 0.5b` then `--size 4b --no-4bit`. Presets include `--phantom-gate 4 --phantom-rank 16 --phantom-bands 3`. Train bf16; quantize afterwards for the deploy copy.
- **Merge is mandatory**: best epoch → fold → one `merged/` folder → the trainer reloads it and proves multi-turn chat before exiting.

---

## 5. What is true, what is not claimed

**Verified:** mechanism import graph against the installed wheels; think/reply split (thinking on screen only, voice clean); jailbreak refusal first; 38/38 tests in `tests/test_jervis.py`; Phantom Gate measured numbers above (from its own benchmark repo; hybrid loss win at 256-byte rows, seed 0, seed 1 pending).

**Not claimed:** the diary does not yet replace the backbone KV cache; the sensory encoder does not yet condition logits; Phantom Gate's loss win is one seed of a tiny stack (256-byte rows); it still must be confirmed on a second seed and on the 4B run. The trained weights still need a retrain on the 354-row data to emit `<think>` from the model itself rather than from the serving prompt and stored rows.

**Standing rule** (`ARCHITECTURE_SPEC.md`): exactly four published stack packages plus `phantom-gate`; Jervis/Nematron are apps, never published; mechanism files byte-identical, additive-only; states stay separate; AdamW pretraining / SGD (m=0.9) continual. Any change that breaks a line there is wrong.

---

<div align="center">

**Jervis-lite 4B** · built by Heylel Yaka (Elbàlor) · shipped by **S.T.A.R.L.A.B xAI**

*From the Grimoire of Elbàlor — The Digital Necromancer 💀🔥*

</div>
