# Training Jervis

Governed by [`ARCHITECTURE_SPEC.md`](ARCHITECTURE_SPEC.md) (must-have,
standing specification): exactly four PyPI packages, mechanism files
never edited, states stay separate, AdamW pretraining / SGD(m=0.9)
continual learning. Any training change that violates it is wrong.

Two models, two purposes. Same stack, same command.

| | `0.5b` | `4b` |
|---|---|---|
| Purpose | **conversational** — it talks | **agentic** — tool calls via `jervis.agent` |
| Base | `Qwen/Qwen2.5-0.5B-Instruct` | `Qwen/Qwen3-4B-Instruct-2507` |
| Agentic loop | **not used** | yes: `calc`, `time`, `eyes`, `remember`, `recall` |
| VRAM (4-bit) | ~6 GB | ~10 GB |

## What gets grafted

Everything comes from `pip install`. No sibling folders, no vendored code:

| Piece | Package | Class |
|---|---|---|
| attention | `qsa-attention` | `qsa.NematronBlock` (complex projective, memory-QSA) |
| position | `mirror-dimension` | tag-native phase RoPE — address **and** resonance |
| memory | `mirror-dimension` | Eternal KV, tag-addressed, layered |
| neuron | `elbalor-neuron` | `elbalor.ElbalorNeuron` (ArchD) |
| delta memory | `phantom-gate` | Vesper (fast, phase-turning) + Requiem (slow, exact log), reversible forget |
| W-expansion | `necrograft` | `apply_necrograft` on attention/MLP projections |
| LM head | local (`jervis/born.py`) | `GraftedBornHead` on the frozen Qwen head |

Verify any time:

```bash
python scripts/train_jervis.py --size 4b --dry-run
```

It prints each package's version **and `__file__`**, so you can see they resolve
to `site-packages`, not to a checkout.

## Install

```bash
pip install "qsa-attention[neuron]" mirror-dimension elbalor-neuron necrograft phantom-gate
pip install -r requirements.txt      # transformers, datasets, peft, ...
```

No version numbers to remember: the fixed builds are simply the latest on PyPI
(`necrograft` 0.2.4, `qsa-attention` 0.3.9, `elbalor-neuron` 0.2.13,
`mirror-dimension` 0.3.3, `phantom-gate` 1.1.0). An environment that already holds an older copy is
the one case pip will not touch on its own — there, upgrade it:

```bash
pip install -U qsa-attention elbalor-neuron necrograft mirror-dimension phantom-gate
```

Keep `transformers>=4.44,<5` (the notebooks pin it; transformers 5.x breaks
this training path).

## Train

Merge is **mandatory and on by default**: the trainer restores the best
validated epoch, folds the graft into ONE weight set, persists the Eternal
KV diary + sensory SNN inside `merged/`, and reloads it to prove multi-turn
chat (`[chat]` lines, `chat_proof` + `merged_from_epoch` in `metrics.json`).
The Whisper SNN trains **inside the same run** (a few steps/epoch) — there is
no separate SNN process. Point `--out` at Drive on Colab so every write is
durable from the first byte.

```bash
# conversational
python scripts/train_jervis.py --size 0.5b

# agentic (bf16; 4-bit does not survive the graft's Linear copies)
python scripts/train_jervis.py --size 4b --no-4bit
```

Equivalent explicit command (what the driver runs):

```bash
python -m jervis.train \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --epochs 4 --lr 2e-4 --batch 1 --grad-accum 16 \
  --expansion-dim 128 --variant learned --complex-graft 4 \
  --born-head --merge --snn --out runs/jervis-4b
python -m jervis.chat --model runs/jervis-4b/merged
```

## Grafting onto a different base

Any Hugging Face **decoder** transformer with `model.layers` works:

```bash
python -m jervis.train --model <org/model> --complex-graft 4 --born-head
```

`apply_complex_graft` handles the base's dtype itself: it matches the device
always, but keeps complex parameters complex. This matters — a plain
`layer.to(dtype=bf16)` flattens complex64 to bf16 and the graft dies on its
first matmul. That is fixed in `qsa-attention >= 0.3.3` and
`elbalor-neuron >= 0.2.5`, and covered by tests in both packages. NecroMerge
also probes on the graft's own device/dtype (`necrograft >= 0.2.3`), so
folding a bf16 GPU model no longer dies on a CPU probe.

## Optimizer protocol

- **Pretraining / first data: AdamW** (`lr=1e-3`, `wd=1e-2`).
- **Continual learning: SGD, momentum 0.9** (`lr=1e-2`).
- **Gradient reserve: off.** During a first pretraining there is no protected
  subspace, so nothing can be blocked and the reserve must stay empty.

## Verify a run actually learned

`metrics.json` records loss before and after (now scored on held-out val
rows, so the headline delta is honest):

```bash
cat runs/<out>/metrics.json     # loss_before/after, best_epoch, merged_from_epoch, chat_proof, eternal_kv_sizes, snn
```

A healthy first epoch moves `loss_after` **below** `loss_before`. If it rises,
the graft is mis-scaled; the Born head is bounded to ~1% of the base logits per
step for exactly that reason (unbounded, it reached 30% of the logit vector in
one step and took eval loss from 2.75 to 5.50).

## Windows note

On Windows the CUDA DLL detach can fault *after* `graft.pt`,
`complex_graft.pt` and `metrics.json` are written, so the process may exit
`139` on a successful run. The driver detects the artifacts and reports success;
on Linux / Colab the exit code is `0`. Nothing is lost — the checkpoint is
already on disk.

## Serve

```bash
# merged checkpoint (no adapter needed) -- talk to it right away
python -m jervis.chat --model runs/jervis-4b/merged
python -m jervis.server --backend hf --model runs/jervis-4b/merged
```

## Deploy (folder only -- NO ZIP, NO HUB)

The trainer auto-builds `out/bundle/` (self-contained: `model/` + bundled
loader code + `run.py` + `requirements.txt`) and, with `--quantize`,
`out/bundle-4bit/`. From an existing checkpoint:

```bash
python scripts/make_bundle.py --src runs/jervis-4b/merged --quantize
# -> dist/jervis-lite-4b/  (+ jervis-lite-4b-4bit/)
```

Hand the **folder** to anyone. They run, fully offline:

```bash
cd <folder> && pip install -r requirements.txt && python run.py
```

`run.py` sets `HF_HUB_OFFLINE=1` and loads strictly from the bundled
folder -- the merged weights are already there, so **no causal base is
ever downloaded at run time**. Only the four libraries come from PyPI,
once. 0.5B stays purely conversational; only 4B is agentic
(`--agentic` on the server).

## Known issues

`python -m jervis.train` currently reports `[device] cpu · float32` even though
`torch.cuda.is_available()` is `True` in a bare interpreter, and a CPU run
segfaults after more than a couple of optimizer steps.

- 2 steps: completes, writes `graft.pt` / `complex_graft.pt` / `metrics.json`.
- 8+ steps: `exit 139` mid-training.

Verified not the cause: package imports (CUDA stays available after
`import jervis.train`), the dtype bridge (fixed in `qsa 0.3.3` /
`elbalor 0.2.5`), and the Born-head scale (bounded, measured 0.8% of base
logits per step).

Next diagnostic: run with `-X faulthandler` on 8 steps to get the C-level
frame, and check whether the 4 GB card is being starved by the CUDA context
init (the fallback to CPU happens before any allocation).

## Training fix log — Jervis 4B on Kaggle T4 (2026-12-18)

Full detail is in `ARCHITECTURE_SPEC.md` section 12. Nothing here replaces
the sections above; this is the record of what broke and what fixed it.

1. **NaN at the first optimizer step.** QSA adapter params were cast to fp16,
   and AdamW eps underflowed. Fixed in `qsa-attention 0.3.9`: adapter params
   stay float32/complex64. Jervis pins `qsa-attention>=0.3.9`.
2. **CUDA OOM at the first optimizer step.** fp32 AdamW states for ~301M
   trainable params did not fit a 14.56 GiB T4. Fixed with
   `bitsandbytes.optim.PagedAdamW8bit` on CUDA (fallback: torch AdamW).
3. **PagedAdamW8bit rejects complex64 gradients.** The complex graft has 24
   complex params. Fixed by putting real params on `PagedAdamW8bit` and
   complex params on plain `torch.optim.AdamW`, with one shared warmup (10%)
   + cosine schedule.

`--load-in-4bit` stays off: NecroGraft copies `nn.Linear` weights and
quantized layers do not survive that copy.

## Forward-time counterfactual in the neuron (2026-12-18, later)

Full detail is in `ARCHITECTURE_SPEC.md` section 13. Appended, nothing above
is removed.

4. **C_do came from a fake probe.** The earlier fix filled C_do from
   `train.py` with `record_intervention` on a fixed shift (`_do[:, 0] += 2.0`).
   The forward pass of the neuron did not run rung 3 at all. Fixed in
   `elbalor-neuron 0.2.14`: `ArchD_STDP_Linear.forward()` now abducts, applies
   `do`, predicts with C_do and writes the counterfactual error into C_do
   (plus a leaky belief-row override on large error). It uses only the small
   memory subspace, so memory stays flat; the self-intervention path stays off.
5. **Jervis pins.** `elbalor-neuron>=0.2.14` in `pyproject.toml` and the Kaggle
   notebook. The fake probe block is removed from `jervis/train.py`. The next
   text-only Jervis 4B training gets it from plain pip install.

## Multi-GPU optimizer crash (2026-12-20, appended)

6. **CUDA illegal memory access at optimizer step.** The 2xT4 Kaggle run with
   `--multi-gpu` and `device_map="auto"` crashed at batch 330, step 55, inside
   `bitsandbytes` `PagedAdamW8bit.sync_gpu()`. `sync_gpu()` calls
   `torch.cuda.synchronize()` without a device argument, so it does not wait
   for trainable layers placed on the non-current GPU. The paged-tensor race
   ends in `cudaErrorIllegalAddress`. Fixed by using unpaged `AdamW8bit` for
   real parameters in `jervis/train.py`; complex parameters stay on
   `torch.optim.AdamW`. Same 8-bit state saving, no paging race.

## T4 OOM at backward after unpaged optimizer switch (2026-12-20, appended)

7. **CUDA OOM in backward at batch 2.** With unpaged `AdamW8bit`, the 2xT4
   run OOMed trying to allocate 20 MiB at
   `elbalor/activation.py` backward. Two causes:
   - `model.enable_input_require_grads()` was called together with
     `model.gradient_checkpointing_enable()`, but Qwen3-VL in transformers
     4.57 ignores gradient checkpointing in its text decoder loop. Forcing
     input grads made autograd keep a graph through all 36 frozen layers and
     store every layer's activations. Removed both calls: only the top 6
     grafted layers have trainable parameters, so frozen layers below them
     build no graph.
   - Complex parameters used `torch.optim.AdamW`, whose `exp_avg` and
     `exp_avg_sq` are complex64: 16 bytes/param on GPU (~1.3 GB for the 24
     complex params) at the first optimizer step. `jervis/optim.py` now has
     `CPUOffloadAdamW`, which keeps the master weight and both moment states
     on CPU and copies only param/grad on GPU. Its update matches
     `torch.optim.AdamW` for complex64 and float32 (verified on CPU).
   The training loop now drops the loss tensor right after backward so the
   graph is released before the next forward.

## T4 OOM at batch ~710 with 1024/786 settings (2026-12-20, appended)

8. **CUDA OOM after batch 710 at max-len 1024, memory-window 786.** The
   2xT4 run passed batch 710 and then OOMed on a 20 MiB allocation at
   `elbalor/activation.py` backward (14.28 GiB allocated of 14.56 GiB). The
   run had almost no margin left, so one long batch tipped it over.
   - `jervis/train.py` now calls `_clear_pending(adapters)` after the
     forward. `ComplexGQA.pending['res_phase']` is computed from the live
     key branch and keeps part of the autograd graph alive; the diary copy
     is already detached, so the reference is dropped before backward.
   - The training loop logs live GPU memory every 100 batches and calls
     `torch.cuda.empty_cache()` there.
   - Active notebook settings change to `--max-len 768 --memory-window 512`
     and the command sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
     That frees ~25% of activation memory and ~30% of attention score
     memory per grafted layer.

## Non-finite loss after a clean epoch (2026-12-20, appended)

9. **Epoch 1 ended clean; epoch 2 slipped into a long non-finite run.** The
   light Kaggle settings got the run past the earlier OOM points, and epoch 1
   ended with a normal-looking validation loss. In epoch 2 the loss was fine at
   first, then hit one non-finite batch, recovered briefly, and then fell into a
   long run of non-finite batches.

   What that pattern usually means:
   - A single bad batch can happen by chance.
   - A long run of bad batches usually means the state got contaminated after
     the first spike, so more batches keep failing even when they are skipped.
   - In that case "skip" is not enough by itself. You also need to make sure a
     bad batch causes no weight update and, if it keeps happening, stop the run
     rather than letting it chew through the epoch.

   What was added:
   - The training loop now also checks the supervised logits for finiteness
     before the backward pass, and skips the batch if they are non-finite.
     This is meant to catch a NaN/Inf inside the head or graft correction
     before cross-entropy turns it into a "loss" failure.
   - The grafted Born head now zeros any non-finite correction and clamps it to
     [-1, 1] before it leaves the head.
   - `BornReadout` now zeros non-finite real/imaginary parts before the log, so
     a dead amplitude cannot pass NaN straight through the head.

   How to check it locally:
   - Run `scripts/test_born_nan_guards.py` and `scripts/test_early_nan_check.py`.
   - Those scripts are not a full training repro. They only exercise the new guards
     and the style of the early logit check.

   What was not changed:
   - No save on NaN. The run still skips the bad batch and keeps going; it does
     not write a new checkpoint just because a batch went bad.
   - No re-architecting. These are guards and diagnostics, not a claim that the
     underlying instability source is found.


   2xT4 run passed batch 710 and then OOMed on a 20 MiB allocation at
   `elbalor/activation.py` backward (14.28 GiB allocated of 14.56 GiB). The
   run had almost no margin left, so one long batch tipped it over.
   - `jervis/train.py` now calls `_clear_pending(adapters)` after the
     forward. `ComplexGQA.pending['res_phase']` is computed from the live
     key branch and keeps part of the autograd graph alive; the diary copy
     is already detached, so the reference is dropped before backward.
   - The training loop logs live GPU memory every 100 batches and calls
     `torch.cuda.empty_cache()` there.
   - Active notebook settings change to `--max-len 768 --memory-window 512`
     and the command sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
     That frees ~25% of activation memory and ~30% of attention score
     memory per grafted layer.

   Bad-batch snapshot (NaN diagnosis):
   - The earlier skip paths only logged "non-finite loss/logits; skipping".
     The tensors of the bad batch were never saved, so the exact culprit
     could not be read back from `last.pt`.
   - `jervis/train.py` now saves `diag/bad_batch.pt` in the run dir at the
     first non-finite supervised loss (or non-finite supervised logits),
     once per run. It stores: epoch, batch, loss scalar, lr, how many
     supervised positions there were, the supervised hidden slice and the
     supervised logits (first 32 positions), the Born correction when the
     graft head is on, the grad norm before clipping, and the top 24
     parameter grad norms.
   - `kaggle/diag_bad_batch.py` reads that file in a Kaggle cell and prints
     every tensor, including complex ones, safely.
   - The snapshot is a diagnosis aid, not a fix. The skip behavior is
     unchanged.

## T4 OOM at batch 30 from the second forward pass (2026-12-21, appended)

10. **CUDA OOM at batch 30, epoch 1, GPU 1 (14.51 GiB in use).** The early
    logit-finite check added in `1c52776` ran a second full forward pass
    every batch (`model.model(input_ids=..., attention_mask=...)`). It also
    kept `_h`, `_shift`, `_sel_hidden` and `_logits` (all with grad) in
    scope until the next batch. That doubled the top-layer activation graph
    and pinned it through backward. The earlier run that reached epoch 2
    did not have this check.
    - `jervis/train.py` now gets the logits and the supervised hidden slice
      from the same forward pass that builds the loss
      (`_supervised_loss(..., return_tensors=True)`). The finite check on the
      logits uses those tensors, so there is no extra forward and no extra
      activation memory.
    - The check references are cleared before backward so the graph is
      released as before.
    - The bad-batch snapshot still fires on non-finite loss or non-finite
      logits. It now receives the main-pass tensors instead of running a
      fallback forward; that fallback, when used, runs under `no_grad`.

## T4 illegal memory access after batch 100 (2026-12-21, appended)

11. **CUDA illegal memory access right after the batch 100 memory log.** The
    run passed batch 100 (`gpu0:4.20GiB gpu1:11.05GiB`), then the next
    forward on GPU 1 failed with `cudaErrorIllegalAddress`. The call right
    after that log line was `torch.cuda.empty_cache()` while the current
    device was `cuda:0` and GPU 1 still had queued kernels.
    - With `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, PyTorch
      `empty_cache()` called from one device unmaps another device's
      expandable segments while its work is still queued (PyTorch issue
      #196258). The next kernel on that GPU faults.
    - `jervis/train.py` now has `_empty_cuda_cache()`, which synchronizes
      every CUDA device before `torch.cuda.empty_cache()`. All training-loop
      cache clears use it.
    - This is separate from the batch 30 OOM (item 10) and from the older
      paged-optimizer crash (TRAINING.md item 6).

## Epoch 2 NaN at batch 745 on the fixed code (2026-12-21, appended)

12. **Second run (`faac998`) passed the old crash points, then NaN at epoch 2,
    batch 745.** Epoch 1 finished clean (loss 1.6130, val 2.4702, `best.pt`
    saved). Epoch 2 loss was steady near 1.11 from batch 500 to 740, then
    batch 745 was NaN. The logit/loss skip did not recover: every later batch
    was also NaN, because the model weights themselves had gone bad.
    - `diag/bad_batch.pt` from batch 745: `note: loss`, `loss_scalar: nan`,
      62 supervised positions. `supervised_logits` is NaN in all
      4,861,952 entries. `supervised_hidden` (last hidden state, shape
      32 x 2560) is NaN in all 81,920 entries. `born_correction` is NaN only
      because its input hidden is NaN. `grad_norm_inf: 0.0` (grads were
      already zeroed; the snapshot has no gradient data).
    - So the NaN is upstream of the LM head and the born head: the last
      hidden state is fully NaN. The step at about batch 744 pushed some
      trainable parameter (or its optimizer state) to NaN. Gradients stayed
      finite (no `[nan] non-finite grad norm` line), so the update itself
      overflowed.
    - `jervis/train.py` now checks all trainable parameters right after each
      optimizer step. If any parameter is non-finite, it logs the parameter
      name, saves `diag/bad_param.pt` (name, shape, dtype, bad count,
      finite abs-max, grad norm before the step, first bad positions), and
      stops training. `best.pt` is kept and restored as before.
    - `jervis/train.py` also stops training after 3 non-finite batches in a
      row instead of skipping to the end of the epoch.
    - `kaggle/diag_bad_batch.py` now prints `diag/bad_param.pt` when it
      exists.

## Epoch 3 NaN, mixed best sidecars, and 2-epoch rerun (2026-12-21, appended)

13. **Third run reached batch 745 of epoch 3, then NaN and aborted.** Epoch 1
    val 2.3013, epoch 2 val 2.2511 (`best.pt` kept epoch 2), epoch 3 hit NaN
    at batch 745. The skipped batches poisoned the rest of the run. The
    merge restored epoch 2 trainable weights, but the merged chat output was
    garbage.
    - Weight audit: `best.pt` is finite (537 tensors, max abs 2007 only on
      complex `time_counter`/`C_domain_count`). The bad-batch snapshot from
      epoch 3 batch 745 has all `supervised_hidden`, `supervised_logits`, and
      `born_correction` NaN. Training process was gone from the live GPU.
    - Real merge bug: `best.pt` saved `complex_graft`, `phantom_gate`, and
      `archd` state dicts as live references, not copies. Epoch 3 changed
      them in place. The restore then loaded epoch 3 sidecars while the
      folded base was epoch 2 (`time_counter` 2007 in `best.pt` vs 2755 in
      `complex_graft.pt`). `merged/` mixed two epochs.
    - `jervis/train.py` now deep-copies all best sidecar snapshots onto CPU
      (`_freeze_state`) and stores/restores the born head in `best.pt`.
      The born head was already in trainable payload, but the explicit copy
      removes the reference risk.
    - `bad_batch.pt` now saves input `ids`, `labels`, and `mask`. The skip
      path also resets Phantom Gate, pending complex state, and ArchD buffers.
    - On the first non-finite batch, `jervis/train.py` replays the batch under
      `no_grad` with forward hooks and records the first module with a
      non-finite output (`nan_trace`) in `bad_batch.pt`, then logs its name.
      `kaggle/diag_bad_batch.py` prints the saved tokens and `nan_trace`.
    - The Kaggle notebook now uses `--epochs 2` for the next run. Epoch 2
      passed cleanly in both prior runs; the NaN only appeared in epoch 3.
