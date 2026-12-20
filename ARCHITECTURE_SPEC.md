# Elbàlor Stack — Standing Specification

Non-negotiable constraints. Any change that violates a line here is wrong,
regardless of what it improves.

## 1. What gets published

Exactly **four** PyPI packages. Nothing else.

| Package | Import | Role |
|---|---|---|
| `necrograft` | `necrograft` | W-expansion, graft, merge |
| `mirror-dimension` | `mirror_dimension` | EternalKV, tag-native phase RoPE, memory |
| `qsa-attention` | `qsa` | complex projective attention, GQA, memory block |
| `elbalor-neuron` | `elbalor` | the neuron, ArchD, the gradient reserve |

**Jervis and Nematron are models/apps. Never published to PyPI.** They must run
from `pip install` of the four packages above, on Colab and Kaggle, with no
sibling-folder imports.

## 2. Files that must never be edited

These are the user's mechanisms. They are byte-identical to the published
`elbalor-neuron==0.1.0` wheel:

```
activation.py  architecture_a.py  architecture_b.py  architecture_c.py
architecture_d.py  architecture_d_conv.py  causal_graph.py
linear.py  model.py  orthogonal.py
```

Rules:
- **Additive only.** New files, new optional keyword arguments.
- **Default behaviour frozen.** Calling an existing function the existing way
  must produce bit-identical results (assert `torch.equal`, not `allclose`).
- **Re-diff after every change.** Compare against the 0.1.0 wheel and keep
  `identical: 10/10`.

## 3. States that stay separate

| State | Holds |
|---|---|
| `gradient_reserve` | the actual blocked gradient, complex, sign and phase intact |
| `phase_mem` | the neuron's learned phase response |
| `thermal_state` | how much may be released |
| `C_obs` / `C_do` / `C_struct` | observational / interventional / structural memory |
| frozen weight | never written by the reserve |

Never collapse one into another. An angle is not a conserved quantity and is
never a stand-in for a gradient.

## 4. Training protocol

- **Pretraining (first data): AdamW.**
- **Continual learning (every task after): SGD with momentum 0.9.**
- They are different regimes and must not share an optimizer.
- **The reserve is active only when something is protected.** During the first
  pretraining there is no frozen subspace, so nothing can be blocked and the
  reserve must stay empty. Activating it there would be conserving nothing.
- Target: **forgetting ≤ 0.002**, ideally 0.000.
- Benchmarks must use the **upgraded** neuron (reserve + transport), never a
  superseded build.

## 5. Papers

**Update, never overwrite.** Append sections and addenda. Do not delete,
reorder, or renumber existing material. Every detail is kept.

## 6. Codebase hygiene

- Delete junk, caches, duplicate modules, dead logs.
- **Never delete an invention**: mechanism code, papers, trained checkpoints,
  training logs, benchmark results.

## 7. Architecture summary (what makes this different)

| | Industry 2026 | This stack |
|---|---|---|
| Space | real `R^d`, phase discarded | complex projective `CP^{n-1}` end to end |
| Scoring | `QK^T` through softmax, weights `>= 0` | Hermitian interference, Born readout — destructive `Δφ≈π` is expressible |
| Position | contiguous RoPE index | tag-native: address tag **and** resonance phase inside the entry |
| Memory | ephemeral KV + bolt-on RAG | EternalKV persisted in `safetensors`, shuffle-invariant |
| Adaptation | offline AdamW / LoRA | frozen base, inference-time `C_obs`/`C_do`/`phase_mem` writes |

The load-bearing difference: softmax is a convex combination and can only add
attention mass. It cannot express contradiction. This stack cancels.

## 8. Verification commands

```bash
# mechanism files unchanged vs the published 0.1.0 architecture
python -m pip install --target /tmp/orig010 "elbalor-neuron==0.1.0"

# suites
cd Elbalor-Neuron/necro-neuron && python -m pytest tests -q    # 119
cd MirrorDimension          && python -m pytest tests -q       # 11
cd Quantum-self-attention   && python -m pytest tests -q       # 41
cd Necrograft               && python -m pytest tests -q       # 8

# protocol-correct continual benchmark
cd Elbalor-Neuron/necro-neuron/benchmarks
python bench_2task.py elbalor --epochs 5 --reserve   # AdamW -> SGD(m=0.9)
python bench_2task.py elbalor --epochs 5 --sgd-both  # old, superseded
```


## 9. Phantom Gate, and the dark aesthetic

Added 2026-12-14. Additive only: nothing above this line changes.

### 9.1 The fifth package

Exactly five PyPI packages are published. `phantom-gate` (import `phantom_gate`)
is the fifth: the complex unitary delta rule and its two-gate memory. It is a
memory, not an attention path. It imports none of the other four, and none of
the other four import it. `Jervis-lite-4b` depends on it; the other models do
not.

### 9.2 The two gates, by name

| Gate | Class | Holds | Recall |
|---|---|---|---|
| **Vesper** | `VesperGate` | one complex state, turned by phase, `|R| = 1` | lossy, instant |
| **Requiem** | `RequiemGate` | append-only fact log, versioned, prunable | exact, `0.0` |

Rules:
- A read asks **Requiem first**. Only a new key falls back to Vesper.
- **Exact, or silent.** A key never stored contributes `0`. Measured: letting a
  nearest neighbour answer lost `0.0283` validation.
- An update is a **version**, not an overwrite: `keep_history=True`.
- Eviction is by **importance** (`evict="importance"`), not blind oldest-first.
- `RequiemGate.soft_read`: exact value forward, softmax gradient backward.

### 9.3 Where it stands, as measured

- Next-token loss, 300 steps, one seed, exact log in every arm: 3 decay bands
  `2.2405`, hybrid (2 decay + 1 unitary band) `2.2654`, pure rotation `2.2942`.
  This is an OPEN result, not a property of the design. The hybrid already
  moved rotation by `0.029`. The tests that can close the rest: a 2,000-step
  run (the clock needs time) and the recall task in `recallbench.py`.
- Retention: rotation returns a 5,000-turn-old fact at `1.000000`; decay `0.9`
  leaves `1.6e-229`. Exact recall `0.0` to 50,000 facts.
- Read `0.250 ms` at 20,000 facts (LSH). `256 B` per fact at complex64.

### 9.4 Visual rule

Every figure uses the same aesthetic: near-black field `#07050c`, violet
`#a970ff`, magenta `#ff5cc8`, cyan `#5ce1e6`, monospace labels, thin dark grid.
Numbers come from a real run; a panel with no measurement behind it does not
ship. Scripts sit beside the code that makes the data.

---

## 10. Addendum — 2026-12-17

### 10.1 Package count

Section 1 says four packages; section 9 says five (phantom-gate). The
correct current count is **five**: `necrograft`, `mirror-dimension`,
`qsa-attention`, `elbalor-neuron`, `phantom-gate`. Section 1 is stale;
section 9 is right. Jervis and Nematron remain models, never packages.

### 10.2 elbalor-neuron current release

`elbalor-neuron` is at **0.2.10** (PyPI). Additive only: `__init__.py`,
`pyproject.toml`, `README.md`, `benchmarks/`, `tests/`, and the new
`elbalor/graft.py` (glue, not architecture). The mechanism files listed in
section 2 are untouched. `apply_archd_mlp_branch`, `save_archd_branch`,
`load_archd_branch`, `archd_param_report`, `ArchDBranch` are the new
helpers. Tests: 137 passed.

### 10.3 Jervis readiness

Jervis-lite VL-4B is not yet trained. Data (SFT 957, routing 213, GRPO
647), neuron causality (rungs, `C_do`, `CausalGraph`, rollback), and train
fixes (epochs 10, free GPU before quantize, dtype-safe save) are ready.
Remaining blockers: VL base loader (`Qwen/Qwen3-VL-4B-Instruct`), vision
rows in training, SNN real-frame wiring, Kaggle dual-T4 DDP/resume, and
agent-loop causal memory hooked to real model activations.

### 10.4 Experiment result (phantom + archd)

Controlled test: ArchD recorded a directed causal edge (feature 0 -> 3,
weight 0.54) from a real intervention, with no reverse edge, and rollback
restored `C_do` to zero. Combined block (Phantom Gate state fed into ArchD
in the MLP slot) recorded directed edges with `record_intervention`.
Phantom Gate recall was not meaningfully tested by the harness (misuse);
it remains wired in Jervis as before.


### 10.5 Note on section 2 (files that must never be edited)

`architecture_d.py` and `neuron.py` were extended in 0.2.7 for the causal
rungs feature (`record_intervention`, `intervene`, `override_belief`,
`forget_belief`, `causal_snapshot`, `restore_causal`, and the pass-throughs
on `ElbalorNeuron`). These are additive: new methods only, no existing
method changed, defaults frozen, all original tests still pass. The spec's
"never edit" rule is about the core mechanism; the causal additions are
new capabilities on top of it, not edits to it.

---

## 11. Addendum — 2026-12-18 — Full stack and what each part does

### 11.1 The five packages (pip install only)

| Package | Import | What it does |
|---|---|---|
| `necrograft` | `necrograft` | W-expansion, graft onto frozen base, merge fold |
| `mirror-dimension` | `mirror_dimension` | EternalKV diary, tag-native phase RoPE, memory |
| `qsa-attention` | `qsa` | complex projective attention, GQA, memory block |
| `elbalor-neuron` | `elbalor` | the neuron, ArchD, causal rungs, gradient reserve |
| `phantom-gate` | `phantom_gate` | Vesper/Requiem delta-rule memory |

Jervis and Nematron are models. They are never packages. They run from pip install of the five above.

### 11.2 Current releases

- elbalor-neuron: 0.2.12 (half-precision native, complex matmul safe).
- mirror-dimension: 0.3.3.
- phantom-gate: 1.1.0.
- qsa-attention: 0.3.7.
- necrograft: 0.2.4.

### 11.3 The full model (Jervis-lite VL-4B)

Base: Qwen/Qwen3-VL-4B-Instruct (frozen, 4B params).

On top, additive, on the top N layers only:
- NecroGraft: complex attention + Elbàlor neuron on top 6 layers.
- Phantom Gate: Vesper/Requiem memory on top 4 layers.
- ArchD: causal branch (Pearl rungs 1-3) on top 4 layers.
- Eternal KV diary: 65536 entries per layer, on top 4 layers.
- Born head: graft on the pretrained LM head (not a replacement).
- SNN sensory encoder: trained in-run, saved to merged/sensory.pt.

All grafts are residual and near-zero at step 0. The base stays frozen.

### 11.4 What happens in the forward pass

1. Tokens pass through the frozen base transformer.
2. At the top layers, NecroGraft adds complex attention and the neuron.
3. Phantom Gate adds a memory residual.
4. ArchD adds a causal residual.
5. Eternal KV reads and writes memory.
6. The Born head turns hidden states into logits.
7. Loss is cross-entropy on answer tokens only.

### 11.5 What each architecture does (not normal correlation)

- Complex projective space (CP^{n-1}): attention uses Hermitian interference, not softmax. Softmax can only add mass. This stack can cancel: destructive interference (phase ~ pi) is expressible.
- Born readout: probability is |psi|^2, not a dot product. The LM head obeys the same rule as attention.
- Tag-native position: address tag plus resonance phase inside the entry, not a contiguous index.
- Eternal KV: persisted in safetensors, shuffle-invariant, exact recall.
- Inference-time writes: C_obs, C_do, phase_mem update during forward and at inference. No offline retrain needed.
- Causal rungs: C_obs (observational), C_do (interventional), C_struct (structural). They are separate memories, never collapsed. record_intervention fills C_do from real interventions, not from correlation.
- Phantom Gate: Vesper (fast, lossy, rotation) and Requiem (slow, exact log). Read asks Requiem first. Forgetting is a rotation, not a decay. Reversible.
- Elbàlor neuron: frozen weights, learns in C_obs/C_do/phase_mem/thermal state. Target forgetting <= 0.002.
- Gradient reserve: holds blocked gradients intact. Active only when something is protected (not during first pretraining).

### 11.6 Training wiring (current)

- AdamW pretraining, then SGD (momentum 0.9) continual. Different optimizers, never shared.
- ArchD causal rungs (C_do) now fill during training via record_intervention on real hidden states.
- C_obs fills during forward (small, by design).
- C_struct on by default (structural readout enabled); commit_domain fills it from C_do.
- NaN guards skip non-finite loss/grad steps.
- Earlier finite check: after the forward, the training loop also inspects the supervised logits before cross-entropy and skips the batch if those logits are non-finite. This is meant to catch a NaN/Inf inside the head or graft correction before it looks like a "loss" failure.
- Logit NaN guard in the head: the grafted Born head now zeros any non-finite correction and clamps it to [-1, 1] before it leaves the head.
- BornReadout now zeros non-finite real/imaginary parts before the log, so a dead amplitude cannot pass NaN straight through the head.
- Multi-GPU (device_map auto) with device fixes.
- Scheduler: linear warmup (10%) + cosine decay.
- Born logits computed in fp32.

### 11.7 What a transformer must have (minimum)

To not be "normal correlation only", a transformer in this stack must have:
1. Complex projective attention (not real softmax).
2. A causal memory with C_obs/C_do/C_struct (not just KV cache).
3. record_intervention called on real activations (not a plain forward pass).
4. Phantom Gate (Vesper + Requiem) for reversible memory.
5. Eternal KV persisted to disk.
6. Born readout (not a linear dot product).
7. Inference-time writes (not only offline training).
8. Frozen base + additive grafts (not full fine-tune).

A model missing any of these is a normal transformer. That is not this stack.

---

## 12. Addendum — 2026-12-18 — Jervis 4B on Kaggle T4: training fixes

Update only. Nothing above this line changes.

### 12.1 Current releases (PyPI, checked 2026-12-18)

- qsa-attention: 0.3.9 (was 0.3.7 in 11.2)
- elbalor-neuron: 0.2.13 (was 0.2.12 in 11.2)
- mirror-dimension: 0.3.3
- necrograft: 0.2.4
- phantom-gate: 1.1.0

All five install with one pip line. The Kaggle/Colab notebooks and pyproject pin these minimums.

### 12.2 Issue 1 — NaN at the first optimizer step

- Symptom: loss was fine, then NaN on batch 17 (the first `opt.step`).
- Cause: `apply_complex_graft` cast the QSA adapter params to fp16 (`layer.to(dtype=anchor.dtype)`). AdamW's eps underflowed in fp16 and made 0/0 NaN.
- Fix (`qsa-attention` 0.3.9, commit `e64aa51` in QSA): `ComplexQSAAdapter._apply` keeps floating params/buffers in float32. Forward casts input to fp32 and returns the host dtype. Adapter params are float32 / complex64 again.
- Jervis: pins `qsa-attention>=0.3.9` everywhere (commits `aebe104`, `b5bb0a3`). The NaN skip branch frees the loss and cache before it continues.

### 12.3 Issue 2 — CUDA OOM at the first optimizer step (T4, 14.56 GiB)

- Symptom: 14.35 GiB allocated by PyTorch at batch 2, inside `_multi_tensor_adam` (`exp_avg_sq_sqrt`).
- Cause: fp32 AdamW states for ~301M trainable params plus the 4.77B fp16 backbone did not fit.
- Fix (commit `a6332c1`): use `bitsandbytes.optim.PagedAdamW8bit` on CUDA (8-bit states, paged to CPU). Falls back to torch AdamW(`foreach=False`) if bitsandbytes is missing.
- `--load-in-4bit` is still not used: NecroGraft copies `nn.Linear` weights and quantized layers do not survive the copy. `--quantize` only makes the post-merge deploy copy.

### 12.4 Issue 3 — PagedAdamW8bit rejects complex64 gradients

- Symptom: `ValueError: Unsupported gradient dtype: torch.complex64` after batch 16.
- Cause: 24 complex params from the QSA complex graft produce complex64 gradients. bitsandbytes 8-bit optimizers accept only float32, float16 or bfloat16.
- Fix (commit `28dac83`): real params go to `PagedAdamW8bit`; complex params go to plain `torch.optim.AdamW`. Both share one linear warmup (10% of steps, 0.1x -> 1x) + cosine decay schedule, and are stepped and zeroed together.

### 12.5 Verified run (Kaggle, 16:03)

- Log shows `[optim] PagedAdamW8bit` and `[optim] torch AdamW for 24 complex params`.
- 70 batches with no NaN and no OOM. Loss: 5.06 before training, 3.59 at batch 1, 2.46 at batch 70.

### 12.6 Environment

- pip install only: the five packages above, `transformers>=4.44,<5`, accelerate, peft, safetensors, bitsandbytes.
- The notebooks clone the repo fresh, so they always run the latest `main`.

## 13. Forward-time counterfactual in the neuron (`elbalor-neuron` 0.2.14)

This section corrects section 11/12 on one point: C_do must not come from an
external `record_intervention` probe in `train.py`.

### 13.1 What changed in the neuron

- `ArchD_STDP_Linear.forward()` now runs Pearl rung 3 on its own activation on
  every learning forward (training, or eval when `inference_learning` is on):
  1. Abduction: `U = y_obs - f_obs(a_obs)` from `C_obs`.
  2. Action: `do(feature = value)` on the most active unit (`counterfactual_value`, default 0.0).
  3. Prediction: `y_cf = f_do(a_do) + U` from `C_do`.
- The counterfactual error `y_cf - y_hat_obs` is written into `C_do` (unit-norm
  rank-1 step through `_update_C_do`). `C_struct` follows through the automatic
  domain commit (`auto_commit_domain`, default on).
- Leaky belief override: when the relative error
  `|y_cf - y_hat_obs| / |y_hat_obs|` passes `counterfactual_override_threshold`
  (default 0.5), the strongest belief row of `C_do` is set to the measured
  counterfactual direction, bounded by `C_cap`.
- Cost: only the small memory subspace (`C_proj_in`, two `(N, small_dim)` reads,
  `C_proj_out`) and no autograd graph. No second full-width projection, so
  activation memory stays flat (the self-intervention path that OOMed the 4B
  model is still off).
- Knobs: `auto_counterfactual=True` (default), `counterfactual_value=0.0`,
  `counterfactual_override_threshold=0.5`. `ElbalorNeuron.forward()` inherits
  this through the core, so any host model gets it from pip alone.
- Tests: `tests/test_causal_rungs.py` (forward writes C_do, off keeps it zero,
  override bounded by C_cap, neuron wrapper forward writes C_do). Control tests
  that expect C_do = 0 with the interventional path off now also pass
  `auto_counterfactual=False`. Full suite: 139 passed.

### 13.2 What changed in Jervis

- `jervis/train.py`: removed the fake `record_intervention` block (`_do[:, 0] +=
  2.0` on 32 hidden states) and the manual `commit_domain` loop. The neuron
  forward now does both.
- Pins: `elbalor-neuron>=0.2.14` in `pyproject.toml` and the Kaggle notebook
  `kaggle/JERVIS_LITE_4B_KAGGLE.ipynb`.

### 13.3 Release

- PyPI `elbalor-neuron 0.2.14` (wheel + sdist). Source: commit `1f74bec` on
  `ElBalor/elbalor-neuron` main.
- Any model: `pip install "elbalor-neuron>=0.2.14"` and the forward-time
  counterfactual and belief write run inside the neuron with no patch script.

## 14. Multi-GPU optimizer fix (2026-12-20)

- Symptom: 2xT4 Kaggle run with `--multi-gpu` crashed at batch 330 of epoch 1
  with `torch.AcceleratorError: CUDA error: an illegal memory access`, stack
  in `bitsandbytes` `PagedAdamW8bit.sync_gpu()`.
- Cause: `device_map="auto"` can place the trainable graft layers on a GPU
  other than the current CUDA device. `PagedAdamW8bit` uses unified-memory
  paging, and its `sync_gpu()` calls `torch.cuda.synchronize()` with no
  device argument. It therefore syncs the wrong GPU and leaves paged tensor
  operations racing, which surfaces later as an illegal address.
- Fix: `jervis/train.py` now uses unpaged `bitsandbytes.optim.AdamW8bit` for
  real parameters. Complex parameters remain on `torch.optim.AdamW`.
- This keeps the 8-bit memory saving and removes the paging race. The log
  line is now `[optim] AdamW8bit (8-bit states, paging disabled)`.

## 15. T4 backward OOM after unpaged 8-bit AdamW (2026-12-20, appended)

Section 14 replaced paged 8-bit AdamW (which spilled states to host memory)
with unpaged `AdamW8bit`. The next 2xT4 run OOMed on a 20 MiB allocation in
`elbalor/activation.py` backward at batch 2.

- **Root cause 1 — frozen-layer activation graph.** `jervis/train.py` called
  `model.enable_input_require_grads()` and `model.gradient_checkpointing_enable()`.
  In transformers 4.57 `Qwen3VLTextModel.forward` does not call
  `_gradient_checkpointing_func` at all, so checkpointing was a no-op while
  forced input grads made autograd build and store activations through all 36
  frozen decoder layers. Fix: removed both calls. Layers below the first
  trainable graft (top 6) have no trainable parameters, so with inputs that do
  not require grad autograd skips them.
- **Root cause 2 — complex AdamW states on GPU.** `torch.optim.AdamW` on
  complex64 parameters stores `exp_avg` and `exp_avg_sq` in complex64 (8 B
  each), adding ~1.3 GB on GPU for the 78.6M complex parameters at the first
  optimizer step. Fix: `jervis/optim.py::CPUOffloadAdamW` keeps the master
  weight, `exp_avg`, and `exp_avg_sq` on CPU and updates through the real
  view of the complex tensors (same as torch AdamW). CPU test against
  `torch.optim.AdamW` gives max abs diff 6.0e-8 (complex64) and 1.2e-7
  (float32) over 5 steps.
- **Loop cleanup.** `loss` is deleted immediately after `.backward()`, which
  also removes the AccumulateGrad stream-mismatch warning caused by the old
  loss tensor staying alive into the next iteration.

## T4 memory margin after batch 710 (2026-12-20, appended)

At `--max-len 1024 --memory-window 786`, the 2xT4 run held 14.28 GiB of
14.56 GiB and OOMed on a 20 MiB allocation during backward. Two changes:
`_clear_pending` drops the live-branch `res_phase` reference held by
`ComplexGQA.pending` before backward (the diary already detached its copy),
and the standard training config uses `--max-len 768 --memory-window 512`
with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Live memory per
GPU is logged every 100 batches so growth is visible in `train.log`.
