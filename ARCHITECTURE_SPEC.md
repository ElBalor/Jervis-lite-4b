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
