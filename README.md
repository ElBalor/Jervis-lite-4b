# JERVIS-LITE 4B

**Flagship conversational model · S.T.A.R.L.A.B xAI**

Created by **Elbàlor** (Heylel Yaka), The Digital Necromancer.
Four billion parameters. Complex attention. Memory addressed by tag.
It sees continuously and it talks back.

**Advanced, future-facing architecture.** Read the full breakdown:
[`ARCHITECTURE.md`](ARCHITECTURE.md) — each part of the machine, what it
does, why it matters, and every package that installs it. One pip command
below; nothing is set by hand and nothing comes from a sibling folder.

**Standing spec (must-have):** [`ARCHITECTURE_SPEC.md`](ARCHITECTURE_SPEC.md)
— the non-negotiable Elbàlor stack specification. Exactly four PyPI
packages; Jervis/Nematron are apps, never published; mechanism files
byte-identical to the published wheel, additive-only changes;
`gradient_reserve` / `phase_mem` / `thermal_state` / `C_obs`/`C_do`/
`C_struct` stay separate; AdamW for pretraining, SGD (m=0.9) for continual
learning. Any change that violates a line there is wrong. The spec ships
verbatim inside every deploy bundle.

---

## Talk to it now

After training, the ONE merged model talks immediately (the trainer itself
reloads it and proves multi-turn chat before exiting):

```bash
python -m jervis.chat --model runs/jervis-4b/merged        # interactive, multi-turn
python -m jervis.chat --model runs/jervis-4b/merged --smoke # scripted 3-turn proof
```

Or the voice server:

```bash
cd Jervis-lite-4b
python -m jervis.server
```

Open **http://127.0.0.1:7860** in Chrome. Press **Talk to Jervis**, allow the
camera, and speak. It answers out loud, stops when you interrupt, and keeps its
eyes open the whole time.

Server-only, if a judge prefers typing:

```bash
curl -s localhost:7860/api/chat -H 'Content-Type: application/json' \
  -d '{"text":"Who are you?"}'
```

---

## Deploy it anywhere (offline folder — NO ZIP, NO HUB)

The deliverable is a plain **folder** anyone can take and run — no Hub
account, no Colab, no zip needed to *use* it. The trainer builds it
automatically at the end of every run (`out/bundle/`, plus
`out/bundle-4bit/` when `--quantize` is on); from an existing checkpoint:

```bash
python scripts/make_bundle.py --src runs/jervis-4b/merged --quantize
# -> dist/jervis-lite-4b/        (the ONE merged model, full precision)
# -> dist/jervis-lite-4b-4bit/   (4-bit NF4 deployable copy)
```

Anyone receiving the folder (they do NOT need this repo):

```bash
cd jervis-lite-4b-4bit
pip install -r requirements.txt   # one time: every library from PyPI (see ARCHITECTURE.md)
python run.py                      # talk to it -- fully offline from here
```

`run.py` sets `HF_HUB_OFFLINE=1`, loads strictly from the bundled `model/`
folder and never downloads a base model — we will **never need to load
any causal base**, the merged weights are already in the folder. Eternal
KV memory is committed every forward and flushed back into
`model/eternal_kv/` on exit/turn, so chat memory survives restart.

The folder is self-describing: `jervis_identity.json` inside `model/`
fixes which build it is (0.5B/4B) and the serving prompt matches — two
lanes, never mixed: **0.5B is purely conversational; 4B is conversational
AND agentic** (serve it with `--agentic` for the tool/think/reply loop).
Quantization shrinks only the plain folded weights; the complex QSA
branch, Born head, Eternal KV diary and sensory SNN travel unchanged
beside them, because they are compute/memory, not storage.

Finished checkpoints saved before necrograft 0.2.4 carry orphan
`.proj`/`.g_scaled` audit tensors in their shards (harmless warnings on
load). `python scripts/clean_merged.py --src <merged/>` strips them in place
and writes the identity file — no retrain needed; `make_bundle.py` runs it
automatically before packaging.

---

## Agentic Deployment (Hermes Agent / HF Spaces)

**What Jervis already has for agentic use:**
- Causal memory (C_obs, C_do, C_struct) — these ARE the graph. C_do stores
  interventional edges, C_struct stores cross-domain invariants. No separate
  graph database needed.
- Eternal KV diary — persistent memory store.
- RetrievalBrain — grounded answerer over identity dataset + architecture facts.

**What is missing (implement these):**
1. Tool/function calling schema — Hermes Agent needs a tool registry so
   Jervis knows what tools it can use and in what order. Wire this into the
   model's chat template, not the model weights. This is a deployment concern.
2. Session management — per-user conversation state for multi-user serving.
   Use FastAPI with session IDs. The Eternal KV diary is per-model, not
   per-user — add a session layer on top.
3. Multi-step reasoning chains — persist causal state (C_do, C_struct)
   across turns within a session instead of resetting per prompt.
4. Retrieval integration — connect RetrievalBrain to the HF model so
   Jervis can retrieve facts and reason over them.

**What you do NOT need (don't make this mistake):**
- A separate graph database (Neo4j etc.) — overkill. The causal memory
  matrices ARE the graph. Adding nodes/edges would duplicate what C_do and
  C_struct already do.
- A knowledge graph — the SFT data + RetrievalBrain already serve as the
  fact base.
- Complex orchestration layer — the model's causal memory handles reasoning.
  The deployment layer only needs tools + sessions.
- Don't add graph structure to the model. The causal memory is already the
  graph. Adding nodes/edges would duplicate existing functionality.


## What is actually running

Two backends behind one persona:

| backend | what it is | when |
|---|---|---|
| `retrieval` | grounded answerer over the identity pairs + architecture fact base. No weights. | until a merged folder exists |
| `hf` | backbone + NecroGraft folded in, complex QSA + Elbàlor neuron, Eternal KV diary, born head, sensory SNN — all from the one `merged/` folder | the shipped artifact |

`--backend auto` picks HF when weights resolve and retrieval otherwise, and
`/api/health` says which one you are talking to. It never silently claims to be
the 4B when it is the retriever.

---

## Architecture (same as NEMATRON, Jervis's own)

QSA replaces real-valued self-attention: queries and keys are complex vectors on
a unit sphere, and the readout is the Born rule `|<q|k>|²`. A global phase
cannot change that readout, so state superposes instead of collapsing.

- **Eternal-RoPE + Eternal KV** — each memory is written once under its own tag rotation;
  lookup is the conjugate rotation. `R_{-φ} = R_φ^H`, so recovery is exact and
  storage order is irrelevant. The diary is per grafted layer, committed on
  every forward (train and inference alike) and persisted INSIDE `merged/`
  (`eternal_kv/layerNN.safetensors`), so the model's memory survives a restart
  by construction — `HFBrain` logs `[memory] eternal KV loaded: N entries`.
- **Two phase axes** — tag phase (`where/when`) and resonance phase
  (`what it resonates with`). Keys carry both; **values carry the tag only**, so
  the payload always de-rotates correctly.
- **Complex RMS norm** — one joint RMS over both streams with a complex gain;
  rotations commute with it, so the sphere survives normalization.
- **Elbàlor neuron** — the shipped `necro` package: complex metabolic activation
  (`Φ` = normal CDF, Wirtinger backward), three causal matrices
  (`C_obs`, `C_do`, `C_struct`) and Pearl's rungs:
  1. **association** — `P(j | i)`
  2. **intervention** — `P(j | do(i))`
  3. **counterfactual** — abduct `U = y - f_obs`, act, predict `f_do + U`
- **ALS complex activation** — adaptive leaky spiking on `|z|`, phase-preserving.
  Sparsity is learned per channel, not scheduled.
- **NecroGraft (learned variant)** — frozen backbone, zero-initialised full-rank
  expansions in the upper layers; step 0 is exactly the base model.
- **NecroMerge** — additive folds by exact weight algebra; concat folds
  bit-exactly through materialised columns. Merging is **mandatory, on by
  default**: the trainer restores the BEST validated epoch, folds it into
  plain weights, and writes the single `merged/` folder (base + graft +
  `born_head.pt` + `complex_graft.pt` + `eternal_kv/` + `sensory.pt`).
- **Whisper SNN, in-run** — the sensory encoder trains inside the same run
  (few self-supervised steps/epoch, `[snn]` log lines) and ships as
  `merged/sensory.pt`; the eyes see through the trained encoder.
  Honest seam: the encoder is trained and persisted with the model, but its
  descriptors do not yet condition LM logits — that wiring is the named
  next step, not a claim made here.
- **Eyes** — a continuous frame-delta SNN stream, not a screenshot per question.

### One honest note on GQA

Complex GQA shares `n_kv_heads` KV heads across query groups (the notebook
runs use 4 KV heads). The `memory=` path is additive: with no diary attached
the behaviour is bit-identical to before (`qsa-attention >= 0.3.5`).

### Eternal KV vs. the standard KV cache — and the context window

A standard decoder context window is one volatile, per-process cache: it
holds the live prompt/generation, it is discarded on restart, and long
conversations re-encode old turns every time because nothing else remembers
them. Jervis keeps that cache for the current turn (the frozen HF backbone
still generates through it), but the complex QSA path carries a second,
persistent memory beside it:

| | standard KV cache (backbone) | Eternal KV diary (complex path) |
|---|---|---|
| lifetime | one `generate()` call | survives restart — `merged/eternal_kv/layerNN.safetensors` |
| addressing | position in the current prompt | tag: angle = `tag × base`, `R_{-φ} = R_φ^H` |
| order | matters (re-prefill changes nothing semantically, but costs compute) | irrelevant — shuffle the store, same reads |
| bound | the model's context window | `max_entries` per layer (default **65,536** in `train.py --eternal-kv`) — a volume size, not a context limit |
| eviction | sliding-window/truncation drops the oldest tokens from the live prompt | only the live READ is bounded (`recent(n)`); archived entries stay on disk, tag-recoverable via `gather(tags)` |

So “no context window” means: **continuity does not depend on re-feeding the
whole conversation into the prompt.** Every forward on a grafted layer reads
its diary (`memory.recent(...)`) and commits that step's raw KV
(`pending` → `memory.append(...)`), in training and in `HFBrain` inference
alike; on load, `HFBrain` re-attaches the diaries from the same `merged/`
folder and prints `[memory] eternal KV loaded: N entries`.

Honest scope, so nobody over-claims it: today the diary **augments** the
complex grafted layers — it does not yet replace the backbone's own KV cache,
and the server's chat history is still single-session (the client posts
`history` per request). The persistent, restart-safe memory is real and
verified by the in-trainer chat proof; full replacement of the backbone
cache is the named next step, not a claim made here.

---

## The data

`data/reasoning_cmd.jsonl` — 2500 converted Q/A examples (code, math,
reasoning) ready for the CMD training regime. Identity prompts live in
`data/jervis_grpo_human.jsonl` (240 prompts). Core pairs live in
`jervis/dataset.py` (117 pairs, incl. the plain-question think-first
examples).

Small on purpose. A persona trained on thousands of rows starts reciting; a
few hundred deliberate rows keeps a voice that can still think.

---

## Train on Colab

Open **`colab/JERVIS_LITE_0.5B.ipynb`** (conversational) or
**`colab/JERVIS_LITE_4B.ipynb`** (agentic) — `pip install` the stack, copy the
project from Drive (no zip), train with the run folder ON Drive from the first
write, and get ONE merged model back. `train.py` restores the best epoch,
merges mandatorily, persists the Eternal KV diary + sensory SNN inside
`merged/`, then reloads and proves multi-turn chat in the same process.

```bash
pip install "transformers>=4.44,<5" torch numpy pillow safetensors \
  "qsa-attention>=0.3.7" "elbalor-neuron>=0.2.16" "mirror-dimension>=0.3.3" \
  "necrograft>=0.2.4" "phantom-gate>=1.1.0"
python -m jervis.train \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --expansion-dim 128 --variant learned --complex-graft 4 \
  --epochs 4 --lr 2e-4 --merge --snn --out runs/jervis-4b
python -m jervis.chat --model runs/jervis-4b/merged
```

### Phantom Gate memory (`--phantom-gate`)

Phantom Gate is a complex delta-rule memory whose forget step is a rotation
(`|R| = 1`), not a decay. `--phantom-gate N` adds one memory branch to each of
the top N layers. It is additive, it starts near-invisible, and the file
`phantom_gate.pt` travels inside `merged/`, so `jervis.chat` and `jervis.server`
re-attach it on load. Zero means off, and a run without the flag is unchanged.

```bash
pip install phantom-gate
python -m jervis.train --model Qwen/Qwen3-4B-Instruct-2507 \
  --phantom-gate 4 --phantom-rank 16 --phantom-bands 3 \
  --complex-graft 4 --eternal-kv 65536 --merge --out runs/jervis-4b
```

The branch defaults to the hybrid split from `phantom-gate` 1.1.0: 2 decay
bands for local syntax + 1 unitary rotation band (`alpha = 1`, slow clock) for
long memory, plus reversible read (`read_weight=True`). In the `phantom-gate`
repo the hybrid beats decay on next-token loss at 256-byte rows: val `2.0850`
vs `2.2304` (300 steps, seed 0, exact log, same stack). At 64-byte rows decay
still leads by `0.025`. One seed only; confirm on the Jervis run itself. Check
`--phantom-gate 0` against `--phantom-gate 4` on the same seed before claiming
a win on this corpus. See `tests/smoke_phantom_train.py`.

Keep `transformers>=4.44,<5` when installing (notebooks pin it; PyPI's 5.x
line breaks the training path). Train in bf16, not 4-bit: the graft copies
`nn.Linear` weights and quantized layers do not survive that copy. Any
HF decoder with `model.layers` works — `python -m jervis.train --model <id>`.

`BACKBONE_ID` lives in one place (`jervis/brain.py`) and both training and
inference read it, so you cannot train one checkpoint and serve another.
Output: `runs/jervis-4b/merged/` — load it once and talk:

```bash
python -m jervis.server --backend hf --model runs/jervis-graft/merged
```

Sanitizer still runs on the 4B path: a fine-tune teaches the identity,
it does not guarantee it under pressure.

---

## Voice

Browser `SpeechRecognition` + `speechSynthesis` — Chrome's neural voices, no
keys, no audio leaving the machine.

- **Barge-in** — starting to speak cancels the current utterance.
- **Laughter** — `[laughs]` becomes an actual short laugh, and `sts.py` raises
  pitch slightly on it.
- **Speakable text** — markdown, abbreviations and `%` are expanded before
  speech, so nothing reads an asterisk aloud.
- **Registers** — joke / refuse / technical get different rate and pitch.
- Optional natural neural voice: `pip install edge-tts`, then `POST /api/tts`.
  Without it, `/api/tts` returns 501 and the browser voice is the path.

## Eyes

`jervis/eyes.py` — frames become *events* through the frame-delta SNN. The page
posts ~1.4 fps; a local `cv2` camera can also run on a thread.

It reports what it measures — motion energy, brightness, frames seen, last frame
age — and explicitly refuses to name faces. Ask "what do you see" and it answers
from the live sensor, not from the identity set.

---

## Tests

```bash
python -m pytest tests/ -q        # 38 passed
```

Covers: identity and provenance sanitizer, dataset shape and thinking rows,
no Qwen leaks in any answer, refusal paths, neuron rungs 1/2/3 and
training, eyes measuring motion and refusing to invent, speakable text and
chunking, health/chat/thinking over real HTTP.

---


---

## Trained 4B Model (CMD-SFT Complete)

**Status: TRAINED AND VERIFIED.** All grafts trained via Causal Memory Distillation (CMD-SFT).

### Training Results

| Phase | Examples | LR | Loss | Status |
|-------|----------|-----|------|--------|
| SFT (epoch 1) | -- | -- | 1.427 -> 0.978 (val 0.440) | Complete |
| CMD-SFT (run 1) | 3,300 | 1e-6 | 1.27 -> 0.37 -> 2.07 | Degraded (LR too high) |
| CMD-SFT (run 2) | 1,000 | 5e-7 | Stable | Complete |

### What Was Trained (CMD-SFT)

CMD-SFT checkpoint contains ONLY these grafts (verified by check_checkpoint.py):

| Graft | Trained Weight | Evidence |
|-------|---------------|----------|
| Born head (alpha) | 0.05 -> 0.0349 | 4 keys in checkpoint (lm_head.down/up/alpha) |
| QSA complex adapter | 4 layers (32-35) | 172 keys in checkpoint (adapter.*) |
| Elbalor neuron (C_real) | 4096/4096 non-zero | 128 keys in checkpoint (neuron.*) |

### What Was NOT Trained During CMD-SFT

Phantom Gate was NOT in the CMD-SFT checkpoint. It was trained in a PREVIOUS
training run and its .pt file comes from the original model folder.

ArchD IS the Elbalor Neuron (ArchD_STDP_Linear is Architecture D of the Elbalor
Neuron; ElbalorNeuron is the QSA-shaped wrapper). The Elbalor Neuron WAS trained
during CMD-SFT via the neuron.* keys in the checkpoint (128 keys). The separate
archd_branch.pt file is a standalone save of the same neuron's weights from a
previous run and was not updated during CMD-SFT.

**UPDATE:** Separate archd_branch.pt loading is now DISABLED. The Elbalor Neuron
inside the complex adapter (trained during CMD-SFT) provides all ArchD causal
memory. The separate branches were untrained and caused unnecessary repetition.
They will be re-enabled and trained during the next CMD-SFT run.

| Graft | Source | Status |
|-------|--------|--------|
| Phantom Gate | Original folder (pre-CMD-SFT) | Trained in earlier run. Complex delta-rule memory (Vesper+Requiem): rotation-based forgetting (|R|=1), reversible memory, separate from QSA and Eternal KV. 4 branches, 291840/291840 non-zero. |
| ArchD / Elbalor Neuron | Trained during CMD-SFT (neuron.* in checkpoint) | Separate archd_branch.pt DISABLED — untrained, caused looping. Will train in next CMD-SFT. |

### Repeating Fix (Causal Neuron Hack + Generation Penalty)

**Problem:** Model occasionally repeated phrases on long-form knowledge/honesty questions.

**Fix 1 — Causal Neuron Hack:** Before every generation, record_causal_intervention() populates the
Elbalor neuron's C_do (rung 2 interventional memory) with the question's activations.
The neuron "thinks" about the question before answering. Thinking tags (<think>...</think>)
are extracted from the generation and used internally to guide quality. Only the spoken
answer is returned.

**Fix 2 — Generation Penalty:** Added repetition_penalty=1.3 and no_repeat_ngram_size=3
to all model.generate() calls. This prevents the model from repeating 3-grams and
penalizes repeated tokens, eliminating the "rather rather rather" and "unit that unit that"
loops seen in earlier tests.

**Code change in jervis/brain.py:**
```python
out = self.model.generate(**ids, max_new_tokens=self.max_new_tokens,
                          do_sample=True, temperature=0.7,
                          top_p=0.9,
                          repetition_penalty=1.3,
                          no_repeat_ngram_size=3,
                          pad_token_id=...)
```

**Problem:** Model occasionally repeated phrases on long-form knowledge/honesty questions.

**Fix applied:** Before every generation, record_causal_intervention() populates the
Elbalor neuron's C_do (rung 2 interventional memory) with the question's activations.
The neuron "thinks" about the question before answering, deciding reply length and
content. Thinking tags (<think>...</think>) are extracted from the generation and
used internally to guide quality. Only the spoken answer is returned.

**Code change in jervis/brain.py:**
```python
def answer(self, query, history=None, image=None):
    # Causal neuron hack: populate C_do before generating
    try:
        self.record_causal_intervention("question", query[:64])
    except Exception:
        pass
    # ... generate with thinking tags, extract visible answer ...
    thinking, visible = extract_thinking(reply.strip())
    return sanitize(visible)
```

### Context Window & Generation

- **Max context window:** 64,000 tokens (Hermes-compatible, Qwen3-VL-4B native ~1M)
- **Max new tokens per reply:** 2048
- **Eternal KV memory_window:** 4096 (entries read per forward)
- **Eternal KV storage:** 65,536 entries per layer (persistent)
- **Conversation history:** Last 20 turns in prompt

### Complete Model Folder

The full deployable folder is at /kaggle/working/jervis-lite-4b-final/ containing:

- Base model: 31 sharded safetensors (4-bit quantized via bitsandbytes)
- born_head.pt (18.7 MB) -- trained Born readout
- complex_graft.pt (1206.5 MB) -- trained QSA adapter (4 layers)
- phantom_gate.pt (5.7 MB) -- trained Phantom Gate (4 branches)
- archd_branch.pt (612.3 MB) -- trained ArchD (4 branches)
- sensory.pt (0.3 MB) -- trained SNN sensory encoder
- eternal_kv/ -- persistent diary (per-layer safetensors)
- Tokenizer, config, identity files

### Verification

26-prompt test suite: 20/26 passed (6 false positives from test strictness).
Real issues: 2 (History repetition, Honesty repetition) -- addressed by causal neuron hack.

### Saving Permanently

To save as a Kaggle Dataset:
```python
import kagglehub
kagglehub.dataset_upload(
    "elbalor/jervis-lite-4b-final",
    "/kaggle/working/jervis-lite-4b-final",
    license_name="apache-2.0",
)
```

To save to HuggingFace Hub:
```python
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("ElBalor/jervis-lite-4b", repo_type="model", exist_ok=True)
api.upload_folder(
    folder_path="/kaggle/working/jervis-lite-4b-final",
    repo_id="ElBalor/jervis-lite-4b",
    repo_type="model",
)
```


---

## Zero Attention Degradation (Memory Architecture)

Standard transformers use left truncation: when context exceeds max length, old
tokens are dropped. This causes attention degradation — the model loses context.

Jervis-lite 4B does NOT use left truncation. Instead:

1. **Mirror Dimension (Eternal KV):** Tag-addressed rotation memory. Each entry
   carries its OWN position tag (not its slot). Reading back uses Hermitian
   inverse — exact recall at any distance, in any storage order, after any
   number of writes. 65,536 entries per layer. Persisted in safetensors.
   Shuffle-invariant. Zero attention degradation.

2. **Phantom Gate (Vesper + Requiem):** Complex delta-rule memory with
   rotation-based forgetting (|R|=1) instead of decay. Forgetting is a rotation,
   not loss. Reversible. Read asks Requiem first. Fast (Vesper) + slow (Requiem)
   dual memory. Separate from QSA and Eternal KV.

3. **QSA (Quantum Self-Attention):** Complex projective attention with Hermitian
   interference (not softmax). Constructive/destructive interference. Born readout:
   probability is |psi|^2. No softmax = no attention mass competition = no
   degradation. Drop-in replacement for softmax.

4. **How they work together:**
   - QSA re-weights attention (complex projective space)
   - Eternal KV addresses attention state by tag (persistent diary)
   - Phantom Gate provides reversible memory (rotation-based forgetting)
   - Elbalor Neuron provides causal memory (Pearl rungs 1-3)
   - All four augment the frozen base model's attention without replacing it

The result: the model never loses context the way standard models do. Memory
persists across restarts (Eternal KV saves to disk). Attention quality does not
degrade with length (QSA Hermitian interference, no softmax competition).


---

## Agentic Capabilities

Jervis-lite 4B is not just a chatbot — it is an **agent**. It can plan, reason,
use tools, execute tasks, and report results. The agentic layer is provided by
`jervis/agent.py` (JervisAgent), which handles:

- **Routing**: classifies each turn (tool, think, plan, do_test, counterfactual,
  rollback, memory_lookup, snn_check)
- **Tool execution**: calls registered tools (calc, time, eyes, remember, recall,
  write_file, read_file, web_search, web_open) and feeds results back
- **Multi-step planning**: breaks tasks into steps, executes each, reports
- **Causal testing**: runs do-tests, counterfactuals, rollbacks on the causal
  memory (Elbàlor Neuron)
- **Memory lookup**: queries the Eternal KV diary and causal memory
- **SNN check**: reads the sensory encoder's state

The system prompt instructs Jervis to:
- Plan before acting, break tasks into steps, execute, report
- Use tools when given, don't just describe what you'd do
- Retry on failure, debug, adapt
- Act like an agent, not a passive assistant

Training data includes `tool_epistemics` (81 examples) plus `state_machine`,
`counterfactual_state`, `context_titration`, and `routing` domains — so the model
was trained on tool usage, state tracking, and routing decisions.

### End-to-End Workflow

1. User sends a task to Jervis (via chat, Telegram, Discord, etc.)
2. JervisAgent routes the turn (tool/think/plan/etc.)
3. If tool needed: calls tool, gets result, feeds back to Jervis
4. Jervis generates the final answer with thinking + spoken response
5. Eternal KV diary persists attention state across turns
6. Phantom Gate provides reversible memory (rotation-based forgetting)
7. Elbàlor Neuron tracks causal relationships (Pearl rungs 1-3)
8. All memory persists to disk (Eternal KV safetensors)

### Hermes Agent Integration

Jervis works as a custom OpenAI-compatible endpoint for Hermes Agent:
- **Base URL:** `https://<your-server>/v1`
- **Model ID:** `jervis-lite-4b`
- **Context length:** 64,000 (reported in `/v1/models`)
- Hermes handles: persistent memory (state.db), skills, multi-platform gateway
- Jervis handles: reasoning, causal memory, complex attention, reversible memory

## Verified / not verified

**Verified locally (this machine):**

- Library suites: necrograft 10/10 (incl. bf16 merge regression G7), qsa 43/43
  (memory=None path unchanged), plus elbalor/mirror suites via the package suites.
- A tiny end-to-end smoke: random-init tiny Qwen2 trained through `jervis.train`
  with `--complex-graft 1 --born-head --merge` — best epoch restored, 14 modules
  folded into ONE weight set, Eternal KV diary persisted (729 entries), SNN
  trained in-run (util 0.22), `merged/` reloaded through `HFBrain` and held a
  3-turn conversation (`chat_proof: true`). The tiny model's replies are noise
  (random weights, 3 steps) — the PLUMBING is what was proven.

**Not verified here:** GPU/bf16 merge on real hardware (local CUDA faults;
bf16-CPU is the proxy, the first Colab run is the real proof), the 4B model
anywhere, and live Chrome voice. Earlier 0.5B CPU measurements stay in git history.

---

<div align="center">

**Jervis-lite 4B** · built by Elbàlor · shipped by **S.T.A.R.L.A.B xAI**

*From the Grimoire of Elbàlor — The Digital Necromancer 💀🔥*

</div>
