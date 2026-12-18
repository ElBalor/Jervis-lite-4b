# Continual Learning Transformer — Architecture Guide

This document describes the full stack needed to build a transformer that does
true continual learning. It is not tied to any one model. Jervis is one
instance. Any transformer built this way follows the same rules.

## 1. What makes this different from a normal transformer

A normal transformer uses real numbers, softmax attention, a linear head, and
an ephemeral KV cache. It learns only by offline gradient steps. It forgets.

This stack uses:
- Complex projective space (CP^{n-1}) end to end. Attention uses Hermitian
  interference, not softmax. Softmax can only add mass. This stack can cancel:
  destructive interference (phase ~ pi) is expressible.
- Born readout: probability is |psi|^2, not a dot product. The LM head obeys
  the same rule as attention.
- Tag-native position: address tag plus resonance phase inside the entry, not
  a contiguous index.
- Eternal KV: persisted in safetensors, shuffle-invariant, exact recall.
- Inference-time writes: C_obs, C_do, phase_mem update during forward and at
  inference. No offline retrain needed.
- Frozen base + additive grafts. The base never moves.

## 2. The five packages (pip install only)

| Package | Import | Role |
|---|---|---|
| necrograft | necrograft | W-expansion, graft onto frozen base, merge fold |
| mirror-dimension | mirror_dimension | EternalKV diary, tag-native phase RoPE, memory |
| qsa-attention | qsa | complex projective attention, GQA, Born readout, memory block |
| elbalor-neuron | elbalor | the neuron, ArchD, causal rungs, gradient reserve |
| phantom-gate | phantom_gate | Vesper/Requiem delta-rule memory |

A model is never a package. It runs from pip install of the five above.

## 3. Mandatory components (all required)

A model missing any of these is a normal transformer. That is not this stack.

1. Complex projective attention (not real softmax).
2. A causal memory with C_obs, C_do, C_struct (not just KV cache).
3. record_intervention called on real activations (not a plain forward pass).
4. Phantom Gate (Vesper + Requiem) for reversible memory.
5. Eternal KV persisted to disk.
6. Born readout (not a linear dot product).
7. Inference-time writes (not only offline training).
8. Frozen base + additive grafts (not full fine-tune).

## 4. What each component does

- NecroGraft: wraps frozen decoder layers. Adds complex attention + Elbalor
  neuron on top N layers. Zero-init at step 0.
- Elbalor neuron: frozen weights. Learns in C_obs, C_do, phase_mem,
  thermal_state. Target forgetting <= 0.002.
- ArchD: causal branch (Pearl rungs 1-3) on top N layers. Holds C_obs, C_do,
  C_struct. record_intervention fills C_do from real interventions.
- Phantom Gate: Vesper (fast, lossy, rotation) + Requiem (slow, exact log).
  Read asks Requiem first. Forgetting is a rotation, not a decay. Reversible.
- Eternal KV: 65536 entries per layer. Persisted in safetensors.
- Born head: graft on the pretrained LM head. At step 0 returns base logits.
- SNN sensory encoder: trained in-run. Optional but recommended.

## 5. Forward pass

1. Tokens pass through the frozen base transformer.
2. At the top layers, NecroGraft adds complex attention and the neuron.
3. Phantom Gate adds a memory residual.
4. ArchD adds a causal residual.
5. Eternal KV reads and writes memory.
6. The Born head turns hidden states into logits.
7. Loss is cross-entropy on answer tokens only.

## 6. Belief override and forget (leaky control)

The neuron can change its mind. These methods exist on every ArchD layer:

- intervene(activation, feature, value): predict under do(feature := value).
- override_belief(feature, target, value): force C_do[feature, target] = value.
  Use when a real test contradicts what the neuron believed.
- forget_belief(feature, target=None): erase one belief, or a whole row.
- causal_snapshot / restore_causal: save and roll back causal state.

This is the leaky part: beliefs are not frozen. They update, override, and
forget on demand. That is what makes continual learning possible without
retraining weights.

## 7. Causal rungs (not correlation)

- C_obs: observational. Fills during forward (small).
- C_do: interventional. Fills via record_intervention on real activations.
  A plain forward pass alone does not populate it.
- C_struct: structural. On by default (structural readout enabled).
  commit_domain fills it from C_do.

They are separate memories. Never collapse them. They hold directed effects,
not correlations.

## 8. Training protocol

- Pretraining: AdamW.
- Continual learning: SGD with momentum 0.9.
- Different optimizers. Never shared.
- Reserve active only when something is protected. Empty during first
  pretraining.
- NaN guards skip non-finite steps and reset state.
- Half precision: complex core runs in float32. All state buffers stay
  float32. Never cast them to half.

## 9. Half precision (fp16/bf16)

The complex core input is cast to float32 complex before matmul. C_proj_in,
C_proj_out, heads, and all state buffers (thermal_mag, C_real, C_do, etc.)
stay float32. This prevents precision loss and NaN on T4 (fp16) and Ampere
(bf16).

## 10. How to verify

- C_do must be non-zero after record_intervention.
- Rollback must restore C_do to zero.
- Phantom Gate exact read error must be 0.0.
- Loss must stay finite across a full epoch.

A model that passes these is a true continual learning transformer. A model
that fails them is a normal transformer.
