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

- elbalor-neuron: 0.2.13 (half-precision native, complex matmul safe).
- mirror-dimension: 0.3.3.
- phantom-gate: 1.1.0.
- qsa-attention: 0.3.8.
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
