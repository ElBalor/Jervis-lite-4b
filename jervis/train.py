"""Train Jervis on the 4B backbone, then fold everything into a loadable model.

    python -m jervis.train --model Qwen/Qwen3-4B-Instruct-2507 --merge

Pipeline (identical locally and on Colab):

  1. load the one backbone id that inference also uses;
  2. freeze it;
  3. **NecroGraft (learned)** the upper projections — zero-init, so step 0 is
     bit-identical to the pretrained model;
  4. optionally **bolt on the complex QSA path** (complex GQA + Elbàlor neuron)
     as zero-init adapters on the top layers — the new architecture, without
     touching a single pretrained weight;
  5. SFT on the 100 identity pairs, prompt-masked;
  6. fold the linear grafts with NecroMerge into plain weights;
  7. write a folder you can download and serve:
        merged/            base + folded graft (safetensors)
        complex_graft.pt   the complex adapters (re-attached on load)
        model_card.md

Why the complex path is saved separately and not "merged": a residual complex
attention branch is not a re-parameterisation of a real one, so folding it
would be a lie. The linear graft *is* a re-parameterisation, so it folds
exactly, and that is what NecroMerge does. Everything the model needs to run
lives in the output folder either way.
"""

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import datetime
import gc
import json
import math
import pathlib
import sys
import time
import traceback

import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------
# Logging. A training run that dies silently is the one bug that wastes a
# whole Colab session, so every line goes to stdout *and* to train.log,
# flushed immediately. `python -u` in the notebook helps, but print() with
# flush=True works even when the output is piped through tee.
# --------------------------------------------------------------------------
_LOG_FH = None


def _stamp():
    return datetime.datetime.now().strftime("%H:%M:%S")


def log(msg=""):
    line = f"[{_stamp()}] {msg}" if msg else ""
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        print(line.encode("ascii", "backslashreplace").decode("ascii"),
              flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(line + chr(10))
        _LOG_FH.flush()
        os.fsync(_LOG_FH.fileno())


def _open_log(path):
    global _LOG_FH
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _LOG_FH = open(path, "a", encoding="utf-8", buffering=1)
    return _LOG_FH


def _hints(exc):
    """Actionable next steps for the failures that actually kill Colab runs."""
    name = type(exc).__name__ + " " + str(exc)
    if "out of memory" in name.lower() or "OutOfMemoryError" in name:
        return [
            "GPU OUT OF MEMORY -- nothing is recoverable from a dead process.",
            "Fixes, cheapest first: shrink the diary hot read with "
            "--memory-window 256; drop --max-len to 512; drop --batch to 1;",
            "drop --complex-graft (the complex adapters are the memory hog);",
            "restart the runtime (Runtime > Restart) to clear fragmentation "
            "(or rerun with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True).",
            "best.pt from earlier epochs is still in --out if the run got that far.",
        ]
    if "No such file" in name or "FileNotFound" in name:
        return [
            "A file the trainer needs is missing. Check cell 3 copied the project",
            "into /content and cell 5 copied the data files into /content/data.",
        ]
    return []

from .brain import BACKBONE_ID
from .dataset import DATA, build

# Patch elbalor's ArchD for half precision: run internals in float32.
try:
    import elbalor.architecture_d as _ad_mod
    _p = _ad_mod.__file__
    _src = open(_p, encoding="utf-8").read()
    _robust_z = "z = (torch.complex(x.real.float(), x.imag.float()) if x.is_complex() else torch.complex(x.float(), torch.zeros_like(x, dtype=torch.float32))) @ self.weight.to(torch.complex64).t() + self.bias.to(torch.complex64)"
    for _old in ("z = x @ self.weight.t() + self.bias",
                 "z = x.to(self.weight.dtype) @ self.weight.t() + self.bias",
                 "z = x @ self.weight.t().to(x.dtype) + self.bias.to(x.dtype)"):
        if _old in _src:
            _src = _src.replace(_old, _robust_z)
    _robust_zdo = "z_do = (torch.complex(x_do.real.float(), x_do.imag.float()) if x_do.is_complex() else torch.complex(x_do.float(), torch.zeros_like(x_do, dtype=torch.float32))) @ self.weight.to(torch.complex64).t() + self.bias.to(torch.complex64)"
    for _old in ("z_do = x_do @ self.weight.t() + self.bias",
                 "z_do = x_do.to(self.weight.dtype) @ self.weight.t() + self.bias"):
        if _old in _src:
            _src = _src.replace(_old, _robust_zdo)
    open(_p, "w", encoding="utf-8").write(_src)
except Exception:  # noqa: BLE001
    pass
try:
    import elbalor.model as _em_mod
    _p = _em_mod.__file__
    _src = open(_p, encoding="utf-8").read()
    _old = "    def forward(self, x, task_idx=0):\n        x = torch.complex(x, torch.zeros_like(x))\n"
    _new = ("    def forward(self, x, task_idx=0):\n"
            "        in_dtype = x.dtype\n"
            "        x = torch.complex(x.float(), torch.zeros_like(x, dtype=torch.float32))\n")
    if _old in _src:
        _src = _src.replace(_old, _new)
    _old2 = ("        if self.task_bias_mode == \"fixed\":\n"
             "            return self.heads[task_idx](h)\n"
             "        return self.heads[0](h)")
    _new2 = ("        if self.task_bias_mode == \"fixed\":\n"
             "            return self.heads[task_idx](h).to(in_dtype)\n"
             "        return self.heads[0](h).to(in_dtype)")
    if _old2 in _src:
        _src = _src.replace(_old2, _new2)
    open(_p, "w", encoding="utf-8").write(_src)
except Exception:  # noqa: BLE001
    pass
# Patch graft.py so ArchD is not cast to the host (half) dtype.
try:
    import elbalor.graft as _gf_mod
    _p = _gf_mod.__file__
    _src = open(_p, encoding="utf-8").read()
    _old = ("        if anchor is not None:\n"
            "            branch.to(device=anchor.device)\n"
            "            if anchor.is_floating_point():\n"
            "                branch.to(dtype=anchor.dtype)\n")
    _new = ("        if anchor is not None:\n"
            "            branch.to(device=anchor.device)\n")
    if _old in _src:
        _src = _src.replace(_old, _new)
    open(_p, "w", encoding="utf-8").write(_src)
except Exception:  # noqa: BLE001
    pass
# Runtime guard: pin ArchD real submodules to float32 even if a cast slipped.
try:
    import torch as _t
    import elbalor.architecture_d as _ad
    import elbalor.model as _em
    _orig_ad_apply = _ad.ArchD_STDP_Linear._apply
    def _ad_apply(self, fn, recurse=True):
        out = _orig_ad_apply(self, fn, recurse)
        for _m in (getattr(self, "C_proj_in", None),
                   getattr(self, "C_proj_out", None)):
            if _m is not None:
                _m.to(_t.float32)
        return out
    _ad.ArchD_STDP_Linear._apply = _ad_apply
    def _em_apply(self, fn, recurse=True):
        out = _t.nn.Module._apply(self, fn, recurse)
        for _h in getattr(self, "heads", []):
            _h.to(_t.float32)
        return out
    _em.ArchD_MLP._apply = _em_apply
except Exception:  # noqa: BLE001
    pass


def _find_decoder_layers(model):
    """Locate the transformer block list for any HF causal/VL model."""
    import torch.nn as nn
    found = []

    def rec(m):
        if isinstance(m, nn.ModuleList) and len(m) > 0:
            first = m[0]
            if (hasattr(first, "self_attn") or hasattr(first, "attention")
                    or hasattr(first, "mlp")):
                found.append(m)
        for c in m.children():
            rec(c)

    rec(model)
    if not found:
        # fallback to common attribute paths
        for path in ("model.layers", "model.language_model.layers",
                     "language_model.model.layers", "model.decoder.layers",
                     "transformer.h", "layers"):
            obj = model
            for part in path.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if obj is not None:
                try:
                    found.append(list(obj))
                except Exception:  # noqa: BLE001
                    pass
                break
    if not found:
        return None
    # pick the deepest / longest list
    return max(found, key=lambda x: len(x))


def _pick_kv_heads(n_heads, cap=4):
    for k in range(min(cap, n_heads), 0, -1):
        if n_heads % k == 0:
            return k
    return 1


def load_pairs(path, tok):
    _t = getattr(tok, "tokenizer", tok)
    _eos = getattr(tok, "eos_token", None) or getattr(_t, "eos_token", "")
    _apply = getattr(_t, "apply_chat_template", None) or getattr(tok, "apply_chat_template", None)
    rows = []
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        msgs = row["messages"]
        prompt = _apply(msgs[:-1], tokenize=False,
                        add_generation_prompt=True)
        full = prompt + msgs[-1]["content"] + _eos
        rows.append((prompt, full))
    return rows


def tokenize(rows, tok, max_len=512):
    _t = getattr(tok, "tokenizer", tok)
    out = []
    for prompt, full in rows:
        p_ids = _t(prompt, add_special_tokens=False)["input_ids"]
        f_ids = _t(full, add_special_tokens=False, truncation=True,
                    max_length=max_len)["input_ids"]
        labels = list(f_ids)
        for k in range(min(len(p_ids), len(labels))):
            labels[k] = -100
        out.append({"input_ids": f_ids, "labels": labels})
    return out


def collate(batch, pad_id):
    width = max(len(b["input_ids"]) for b in batch)
    ids, labels, mask = [], [], []
    for b in batch:
        pad = width - len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        mask.append([1] * len(b["input_ids"]) + [0] * pad)
    return (torch.tensor(ids), torch.tensor(labels), torch.tensor(mask))


def _thermal_mean(adapters):
    vals = []
    for layer in adapters or []:
        core = getattr(layer.adapter.neuron, "core", None)
        mag = getattr(core, "thermal_mag", None)
        if mag is not None:
            vals.append(float(mag.mean()))
    return sum(vals) / len(vals) if vals else 0.0


def _moving_dot(batch=2, steps=8, size=32, channels=3, seed=None):
    """Synthetic event stream for in-run SNN training (same generator the
    standalone ``scripts/train_snn.py`` uses, inlined so the one-model run
    does not import from scripts)."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    frames = torch.zeros(batch, steps, channels, size, size)
    for b in range(batch):
        y = torch.randint(size // 4, 3 * size // 4, (1,), generator=g).item()
        for t in range(steps):
            x = int((t + 1) * (size - 2) / (steps + 1))
            frames[b, t, :, y:y + 3, x:x + 3] = 1.0
    return frames


def _diary_sizes(diaries):
    return [getattr(d, "size", 0) for d in (diaries or [])]


def _diary_commit(adapters, enabled):
    """Suspend/resume Eternal KV commits on every grafted layer.

    Eval and probe forwards must READ the diary (that is the trained
    behaviour being measured) but must not GROW it: validation batches
    committed like training steps used to pollute the shipped memory and
    evict real entries at the cap. Layers without the knob are untouched."""
    for layer in adapters or []:
        if hasattr(layer, "commit_enabled"):
            layer.commit_enabled = bool(enabled)


ARCHD_BRANCHES = []


def _clear_pending(adapters):
    """Drop the last forward's pending KV dicts after the diary commit.

    ``ComplexGQA.pending['res_phase']`` is computed from the live key branch
    and is not detached, so it keeps a slice of the autograd graph alive
    after the forward. The diary already copied and detached it during the
    commit, so the reference is safe to drop before backward.
    """
    for _l in adapters or []:
        try:
            _l.pending = None
            _a = getattr(_l, "adapter", None)
            if _a is not None:
                _a.pending = None
                _g = getattr(_a, "gqa", None)
                if _g is not None:
                    _g.pending = None
        except Exception:  # noqa: BLE001 - cleanup must never break training
            pass


def _empty_cuda_cache():
    """Clear CUDA cache only after all GPUs finish their queued work.

    With PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, calling
    torch.cuda.empty_cache() while the current device (cuda:0) differs
    from another device that still has queued kernels unmaps segments
    that are still in use (PyTorch issue #196258). The next kernel on
    that GPU raises cudaErrorIllegalAddress. Synchronize every device
    before the cache clear.
    """
    if not torch.cuda.is_available():
        return
    for _dev in range(torch.cuda.device_count()):
        try:
            torch.cuda.synchronize(_dev)
        except Exception:  # noqa: BLE001
            pass
    torch.cuda.empty_cache()


def _freeze_state(obj):
    """Deep-copy a state dict onto CPU so a later epoch cannot mutate it."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu").clone()
    if isinstance(obj, dict):
        return {k: _freeze_state(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_freeze_state(v) for v in obj)
    if isinstance(obj, list):
        return [_freeze_state(v) for v in obj]
    return obj


def _iter_output_tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for v in obj:
            yield from _iter_output_tensors(v)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_output_tensors(v)
    elif hasattr(obj, "last_hidden_state"):
        yield from _iter_output_tensors(obj.last_hidden_state)
    elif hasattr(obj, "logits"):
        yield from _iter_output_tensors(obj.logits)


def _trace_first_nonfinite(model, ids, labels, mask, phantom=None):
    """Replay one bad batch and name the first module with a NaN/Inf output."""
    records = []
    state = {"found": False}
    handles = []

    def _hook(name):
        def _fn(_mod, inputs, output):
            if state["found"]:
                return None
            for t in _iter_output_tensors(output):
                if not (t.is_floating_point() or t.is_complex()):
                    continue
                try:
                    if bool(torch.isfinite(t).all().item()):
                        continue
                    bad = int((~torch.isfinite(t)).sum().item())
                    in_bad = 0
                    for it in _iter_output_tensors(inputs):
                        if it.is_floating_point() or it.is_complex():
                            in_bad += int((~torch.isfinite(it)).sum().item())
                    records.append({
                        "module": name,
                        "module_type": type(_mod).__name__,
                        "shape": tuple(t.shape),
                        "dtype": str(t.dtype),
                        "nonfinite": bad,
                        "numel": int(t.numel()),
                        "input_nonfinite": in_bad,
                    })
                    state["found"] = True
                except Exception:  # noqa: BLE001 - trace must never break training
                    continue
                break
            return None
        return _fn

    adapters = [m for m in model.modules()
                if hasattr(m, "commit_enabled") and hasattr(m, "adapter")]
    try:
        from .phantom_graft import reset_phantom_gate as _reset_phantom
    except Exception:  # noqa: BLE001
        _reset_phantom = lambda _branches: None  # noqa: E731
    was_training = model.training
    handles = [mod.register_forward_hook(_hook(name))
               for name, mod in model.named_modules() if name]
    _diary_commit(adapters, False)
    _clear_pending(adapters)
    if phantom:
        _reset_phantom(phantom)
    model.eval()
    try:
        with torch.no_grad():
            _ = model(input_ids=ids, attention_mask=mask)
    except Exception as exc:  # noqa: BLE001
        records.append({"error": f"{type(exc).__name__}: {exc}"})
    finally:
        for h in handles:
            try:
                h.remove()
            except Exception:  # noqa: BLE001
                pass
        _diary_commit(adapters, True)
        _clear_pending(adapters)
        if phantom:
            _reset_phantom(phantom)
        if was_training:
            model.train()
    return records


def _supervised_loss(model, ids, labels, mask, return_tensors=False):
    """Cross-entropy over supervised positions only.

    The old path built logits for every position: batch 1 x up to 1024
    tokens x 151,936 vocab in fp32 is hundreds of MB, and on a 15 GB T4
    the 4B run OOMed in the LM head. Only answer tokens carry loss
    (prompt is -100), so run the head on those hidden states alone.
    Same loss, far less memory.

    With ``return_tensors=True`` also returns the logits and the supervised
    hidden slice from THIS forward, so the training loop can check them
    for non-finite values without a second full forward pass.
    """
    base = getattr(model, "model", None)
    if base is None:
        out = model(input_ids=ids, attention_mask=mask)
        logits = out.logits
        labels = labels.to(logits.device)
        shifted = logits[:, :-1].reshape(-1, logits.size(-1)).float()
        loss = F.cross_entropy(shifted, labels[:, 1:].reshape(-1),
                               ignore_index=-100)
        if return_tensors:
            return loss, shifted, None, None
        return loss
    _out = base(input_ids=ids, attention_mask=mask)
    hidden = _out.last_hidden_state
    # Causal rungs now fill inside the neuron's own forward: the Elbàlor
    # cores and the ArchD branches run the forward-time counterfactual
    # (elbalor-neuron >= 0.2.14). No external record_intervention probe.
    shift_hidden = hidden[:, :-1]
    shift_labels = labels[:, 1:].to(hidden.device)
    sel = shift_labels != -100
    if int(sel.sum()) == 0:
        zero = hidden.sum() * 0.0
        if return_tensors:
            return zero, None, None, None
        return zero
    lm_head = model.lm_head
    lm_dev = next(lm_head.parameters()).device
    sel_hidden = shift_hidden[sel].to(lm_dev)
    logits = lm_head(sel_hidden)
    loss = F.cross_entropy(logits.float(),
                          shift_labels[sel].to(logits.device))
    if return_tensors:
        return loss, logits, shift_hidden, sel
    return loss


def _eval_loss(model, rows, tok, device, limit=16):
    """Loss on held-out rows, in eval mode, without leaving the model changed.

    Only the loss is needed here, so gradients stay off and the trained
    weights are untouched. Diary commits are suspended for the same
    reason: scoring must not write into the persistent memory.
    """
    if not rows:
        return None
    was_training = model.training
    model.eval()
    adapters = [m for m in model.modules()
                if hasattr(m, "commit_enabled") and hasattr(m, "adapter")]
    _diary_commit(adapters, False)
    total, seen = 0.0, 0
    with torch.no_grad():
        for i in range(0, min(len(rows), limit), 2):
            ids, labels, mask = collate(rows[i:i + 2], tok.pad_token_id)
            ids, labels, mask = ids.to(device), labels.to(device), mask.to(device)
            loss = _supervised_loss(model, ids, labels, mask)
            total += float(loss)
            seen += 1
    _diary_commit(adapters, True)
    if was_training:
        model.train()
    return total / max(seen, 1)


def _variant_name(args):
    """"0.5b" or "4b" for THIS build -- derived from the model id / data
    filename, never hardcoded. A 0.5B build must never introduce itself
    as 4B (the original bug), and the 4B build must keep its flagship
    identity. An explicit --variant-name always wins."""
    if getattr(args, "variant_name", None):
        return str(args.variant_name).lower()
    text = (str(args.model) + " " + str(args.data)).lower()
    if "0.5b" in text or "0.5" in text:
        return "0.5b"
    return "4b"


def model_card(args, stats, sample):
    variant = _variant_name(args)
    disp = "JERVIS-LITE 0.5B" if variant == "0.5b" else "JERVIS-LITE 4B"
    return f"""# {disp} — identity build

- Base: `{args.model}`
- Variant: {variant} (serving identity derives from jervis_identity.json)
- Graft: NecroGraft ({args.variant}), expansion {args.expansion_dim},
  top {args.num_upper_layers} layers, zero-initialised
- Complex QSA adapters: {args.complex_graft} (complex GQA + Elbàlor neuron)
- Trainable: {stats['trainable']:,} / {stats['total']:,} ({stats['fraction']*100:.3f}%)
- Data: `{args.data}`
- Merge: linear grafts folded with NecroMerge (best epoch)

Sample after merge:

> {sample}

Serve (offline, from this folder alone):

```bash
python -m jervis.chat --model <this folder>
python -m jervis.server --backend hf --model <this folder>
```
"""


def _main_inner():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BACKBONE_ID)
    ap.add_argument("--resume-from", default="",
                    help="path to a merged model folder to continue training "
                         "from (loads trained grafts + eternal KV instead of "
                         "starting from the base model)")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--extra-data", action="append", default=[],
                    help="extra SFT files, e.g. data/routing_sft.jsonl for the 4B agent")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--expansion-dim", type=int, default=128)
    ap.add_argument("--variant", default="learned", choices=["learned", "slice"])
    ap.add_argument("--num-upper-layers", type=int, default=6)
    ap.add_argument("--born-head", action="store_true",
                    help="graft the Born readout onto the pretrained LM head")
    ap.add_argument("--complex-graft", type=int, default=0,
                    help="number of top layers to attach the complex QSA path to")
    ap.add_argument("--phantom-gate", type=int, default=0,
                    help="number of top layers to attach the Phantom Gate "
                         "complex delta-rule memory to (0 = off, bit-identical "
                         "to a run without it)")
    ap.add_argument("--phantom-rank", type=int, default=16,
                    help="latent rank of each Phantom Gate state")
    ap.add_argument("--phantom-bands", type=int, default=3,
                    help="forget bands per Phantom Gate state; the best 200-step "
                         "ablation was 3 bands with phase off (2.4591 val)")
    ap.add_argument("--archd", type=int, default=0,
                    help="number of top layers to attach the ArchD (Pearl "
                         "Rungs 1-3) MLP residual branch to (0 = off, "
                         "bit-identical to a run without it)")
    ap.add_argument("--archd-hidden", type=int, default=0,
                    help="hidden dim of each ArchD MLP block; 0 = keep "
                         "d_model (default)")
    ap.add_argument("--n-kv-heads", type=int, default=0,
                    help="0 = pick the largest divisor of n_heads <= 4")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--multi-gpu", action="store_true",
                    help="spread the model across all visible GPUs")
    ap.add_argument("--out", default="runs/jervis-graft",
                    help="run folder; on Colab point this at Drive so every "
                         "write is durable from the first byte")
    ap.add_argument("--merge", action="store_true", default=True,
                    help="fold the graft into plain weights (NecroMerge). "
                         "MERGE IS MANDATORY: the shipped artifact is always "
                         "out/merged/. Kept as a flag for compatibility; "
                         "use --no-merge only for debugging.")
    ap.add_argument("--no-merge", dest="merge", action="store_false")
    ap.add_argument("--merge-mode", default="auto",
                    choices=["auto", "additive", "concat"],
                    help="NecroMerge contract: auto picks per graft variant")
    ap.add_argument("--eternal-kv", type=int, default=65536,
                    help="max entries in each grafted layer's Eternal KV "
                         "diary; 0 disables persistent memory. Default "
                         "matches EternalMemory's 65,536-entry volume (not "
                         "a context window: archived entries stay on disk and "
                         "are tag-recoverable; only the live read is bounded, "
                         "and a 512-token training step commits ~512 entries, "
                         "so a 4096 cap was exhausted in ~8 steps and then "
                         "truncated the oldest history every forward)")
    ap.add_argument("--memory-window", type=int, default=1024,
                    help="hot-read bound: how many of the newest diary "
                         "entries join each forward as attention columns "
                         "(qsa-attention >= 0.3.9). The diary itself still "
                         "persists in full; this only bounds the per-step "
                         "read, without which attention cost -- and VRAM -- "
                         "grow with every committed entry until the run OOMs "
                         "mid-training. 0 = read the whole diary (legacy).")
    ap.add_argument("--snn", action="store_true", default=True,
                    help="train the Whisper SNN sensory encoder inside "
                         "this run (default on); use --no-snn to skip")
    ap.add_argument("--no-snn", dest="snn", action="store_false")
    ap.add_argument("--snn-steps-per-epoch", type=int, default=2,
                    help="self-supervised SNN steps interleaved per epoch")
    ap.add_argument("--smoke-prompt", default="Who are you?")
    ap.add_argument("--variant-name", default=None,
                    help="serving identity of THIS build: 4b or 0.5b. "
                         "Default: derived from --model/--data (0.5b builds "
                         "must never introduce themselves as 4B). Written to "
                         "merged/jervis_identity.json; HFBrain reads it.")
    ap.add_argument("--bundle", action="store_true", default=True,
                    help="after the chat proof, build the self-contained "
                         "deploy folder (out/bundle/: model/ + loader code + "
                         "run.py + requirements.txt). Folder-only, no zip, "
                         "no hub. Use --no-bundle to skip.")
    ap.add_argument("--no-bundle", dest="bundle", action="store_false")
    ap.add_argument("--quantize", action="store_true", default=False,
                    help="after merging, also write merged-quant/ beside "
                         "merged/: the same one model with 4-bit NF4 "
                         "plain weights (bitsandbytes) so anyone can "
                         "deploy inference on limited hardware. The "
                         "full-precision merged/ stays the source of truth.")
    ap.add_argument("--grpo", action="store_true", default=False,
                    help="after training+merge, run GRPO reinforcement "
                         "on identity/routing using the merged model. "
                         "Generates grpo_winners.jsonl for retraining.")
    ap.add_argument("--skip-chat-proof", action="store_true", default=False,
                    help="skip the HFBrain chat proof (use on Kaggle when "
                         "GPU memory is exhausted after training).")
    ap.add_argument("--chat-device", default="auto",
                    choices=["auto", "cpu"],
                    help="device for chat proof: auto (GPU) or cpu.")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-steps", type=int, default=0,
                    help="cap optimizer steps (CPU smoke test)")
    ap.add_argument("--val-frac", type=float, default=0.15,
                    help="fraction held out to pick the best checkpoint; "
                         "0 disables the split")
    ap.add_argument("--no-viz", action="store_true",
                    help="skip the thermal/causality/KV figures")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    _open_log(out_dir / "train.log")
    log("=" * 72)
    log(f"[train] argv     : {' '.join(sys.argv)}")
    log(f"[train] out dir  : {out_dir}  (train.log lives here)")
    log(f"[train] data     : {args.data}" +
        (f" + {len(args.extra_data)} extra" if args.extra_data else ""))
    log(f"[train] model    : {args.model}  epochs {args.epochs}  lr {args.lr}  "
        f"batch {args.batch} x grad-accum {args.grad_accum}  max-len {args.max_len}")
    log(f"[train] graft    : necrograft {args.variant} x{args.expansion_dim} "
        f"on top {args.num_upper_layers} layers · complex {args.complex_graft} · "
        f"born-head {args.born_head}")
    log(f"[train] eternal  : KV diary {args.eternal_kv} entries/layer · "
        f"hot read {args.memory_window or 'whole diary'} · "
        f"snn {args.snn} ({args.snn_steps_per_epoch}/epoch) · "
        f"merge {args.merge} -> {out_dir / 'merged' if args.merge else '(off)'}")
    log("=" * 72)

    _is_vl = "vl" in str(args.model).lower() or "vision" in str(args.model).lower()
    if _is_vl:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        _ModelCls = AutoModelForImageTextToText
        _TokCls = AutoProcessor
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        _ModelCls = AutoModelForCausalLM
        _TokCls = AutoTokenizer
    from necrograft import apply_necrograft, parameter_report

    if not pathlib.Path(args.data).exists():
        log("[data] building the 100 pairs")
        build()

    # Resume from a merged model: use it as the backbone and load
    # trained graft weights instead of starting from zero-init.
    if args.resume_from:
        # Auto-detect if path doesn't exist
        _rp = pathlib.Path(args.resume_from)
        if not (_rp.is_dir() and (_rp / "config.json").exists()):
            for fallback in ["/kaggle/input/datasets/hylelyaka/jervis-lite",
                             "/kaggle/working/jervis-run/merged"]:
                _fp = pathlib.Path(fallback)
                if _fp.is_dir() and (_fp / "config.json").exists():
                    args.resume_from = fallback
                    break
        args.model = args.resume_from
        args.local_files_only = True
        log(f"[resume] continuing from {args.resume_from}")
    # Auto-detect local model path (for --model pointing to a folder)
    if pathlib.Path(str(args.model)).is_dir() and (pathlib.Path(str(args.model)) / "config.json").exists():
        args.local_files_only = True
    log(f"[backbone] {args.model}")
    tok = _TokCls.from_pretrained(args.model,
                                  local_files_only=args.local_files_only)
    _tok = getattr(tok, "tokenizer", tok)
    if getattr(_tok, "pad_token", None) is None:
        _tok.pad_token = getattr(_tok, "eos_token", None)
    if getattr(tok, "pad_token", None) is None and getattr(tok, "tokenizer", None) is not None:
        tok.pad_token = tok.tokenizer.pad_token
    if getattr(tok, "pad_token_id", None) is None:
        tok.pad_token_id = getattr(_tok, "pad_token_id", None)

    if torch.cuda.is_available():
        # bf16 needs compute capability >= 8 (Ampere+). T4 (7.5) does not
        # support it, and elbalor's complex path breaks on bf16 anyway.
        _cc = torch.cuda.get_device_capability(0)[0]
        dtype = (torch.bfloat16 if _cc >= 8 and torch.cuda.is_bf16_supported()
                 else torch.float16)
        device = "cuda"
    else:
        dtype = torch.float32
        device = "cpu"
    log(f"[device] {device} · {str(dtype).split('.')[-1]}")
    kwargs = {"local_files_only": args.local_files_only}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4")
        kwargs["device_map"] = {"": 0} if torch.cuda.is_available() else "auto"
        model = _ModelCls.from_pretrained(args.model, **kwargs)
    else:
        if args.multi_gpu and torch.cuda.device_count() > 1:
            kwargs["device_map"] = "auto"
            model = _ModelCls.from_pretrained(
                args.model, torch_dtype=dtype, **kwargs)
            device = "cuda:0"
        else:
            model = _ModelCls.from_pretrained(
                args.model, torch_dtype=dtype, **kwargs).to(device)
    # Qwen3-VL in transformers 4.57 ignores gradient_checkpointing in its
    # text decoder loop. Calling enable_input_require_grads() on top of that
    # forced autograd to keep a graph through every frozen layer: all 36
    # layers stored their activations and the 4B run OOMed the 14.56 GiB T4
    # in backward. The graft only touches the top 6 layers, so layers below
    # the first trainable graft carry no trainable parameters and autograd
    # already skips them when their input does not require grad. Do not
    # force input grads or enable checkpointing here (its recompute would
    # also run the diary-commit forward twice on models that do support it).
    model.config.use_cache = False

    _layers = _find_decoder_layers(model)
    # VL configs store hidden_size / num_attention_heads under text_config.
    # Expose them on the top-level config so package helpers that read
    # model.config work unchanged.
    _cfg = getattr(model.config, "text_config", model.config)
    for _attr in ("hidden_size", "num_attention_heads"):
        if not hasattr(model.config, _attr) and hasattr(_cfg, _attr):
            setattr(model.config, _attr, getattr(_cfg, _attr))
    # Monkeypatch the package helpers so VL models (nested language_model)
    # resolve their block list.
    try:
        import necrograft.graft as _ng
        _ng._find_layers = lambda m: (_layers, "layers")
    except Exception:  # noqa: BLE001
        pass
    try:
        import qsa.complex_gqa as _cq
        _cq._blocks = lambda m: _layers
    except Exception:  # noqa: BLE001
        pass
    try:
        import elbalor.graft as _eg
        _eg._blocks = lambda m: _layers
    except Exception:  # noqa: BLE001
        pass
    try:
        import jervis.phantom_graft as _pg
        _pg._blocks = lambda m: _layers
    except Exception:  # noqa: BLE001
        pass
    grafted = apply_necrograft(model, expansion_dim=args.expansion_dim,
                               num_upper_layers=args.num_upper_layers,
                               variant=args.variant,
                               layers=_layers)
    log(f"[necrograft] {len(grafted)} projection modules")

    born = None
    if args.born_head:
        from .born import GraftedBornHead
        vocab = model.get_output_embeddings().weight.shape[0]
        _hs = getattr(model.config, "hidden_size", None) or getattr(getattr(model.config, "text_config", None), "hidden_size", None)
        born = GraftedBornHead(model.lm_head, _hs, vocab)
        model.lm_head = born
        log(f"[born-head] grafted onto the pretrained head ({vocab} tokens), "
              f"zero-init => base logits at step 0")

    adapters = []
    if args.complex_graft:
        from qsa.complex_gqa import apply_complex_graft
        cfg = getattr(model.config, "text_config", model.config)
        n_heads = getattr(cfg, "num_attention_heads")
        kv = args.n_kv_heads or _pick_kv_heads(n_heads)
        _hs = getattr(cfg, "hidden_size", None) or getattr(model.config, "hidden_size", None)
        adapters = apply_complex_graft(
            model, d_model=_hs, n_heads=n_heads, n_kv_heads=kv,
            num_upper_layers=args.complex_graft,
            memory_window=args.memory_window or None)
        # The Elbalor gate neuron defaults to self-intervention (a second
        # complex projection + activation per forward). During training
        # that doubles activation memory and OOMs the 4B model on a
        # 14 GB GPU. Turn it off for training; C_do is filled by the
        # neuron's own forward-time counterfactual (elbalor-neuron >= 0.2.14).
        for _layer in adapters:
            _core = getattr(getattr(_layer.adapter, 'neuron', None), 'core', None)
            if _core is not None:
                _core.do_self_intervention = False
        log(f"[complex-graft] {len(adapters)} layers · {n_heads} heads / "
            f"{kv} kv heads · complex GQA + Elbàlor neuron")

    # Phantom Gate: a residual complex delta-rule memory, one fast state per
    # layer. It is NOT the complex graft and NOT the diary -- it reads and
    # writes its own (rank, rank) complex state. The readout starts small, so
    # the branch is near-invisible at step 0 but still gets a gradient.
    phantom = []
    # Imported up front and given a no-op fallback, because the training loop
    # calls reset_phantom_gate() on every step whether or not the graft is on.
    try:
        from .phantom_graft import (apply_phantom_gate, phantom_param_report,
                                    reset_phantom_gate, save_phantom_gate)
    except Exception as _exc:  # noqa: BLE001 - phantom-gate may be missing
        apply_phantom_gate = None
        reset_phantom_gate = lambda _branches: None  # noqa: E731
        if args.phantom_gate:
            log(f"[phantom-gate] WARNING phantom_gate module unavailable "
                f"({type(_exc).__name__}: {_exc})")
    if args.phantom_gate and apply_phantom_gate is not None:
        try:
            phantom = apply_phantom_gate(
                model, num_upper_layers=args.phantom_gate,
                rank=args.phantom_rank,
                n_bands=args.phantom_bands)
            log(f"[phantom-gate] {phantom_param_report(phantom)} "
                f"· rank {args.phantom_rank} · bands {args.phantom_bands}")
        except Exception as exc:  # noqa: BLE001 - never silent, never fatal
            phantom = []
            log(f"[phantom-gate] WARNING attach failed "
                f"({type(exc).__name__}: {exc}); continuing WITHOUT it. "
                f"Install phantom-gate to enable it.")
            for ln in traceback.format_exc().splitlines():
                log("    " + ln)

    # ArchD (Pearl Rungs 1-3) residual MLP branch, from elbalor-neuron (pip).
    # Additive on top N layers, zero-ish init, trained as its own parameters.
    archd = []
    try:
        from elbalor import (apply_archd_mlp_branch, archd_param_report,
                             save_archd_branch)
    except Exception as _exc:  # noqa: BLE001 - elbalor may be missing
        apply_archd_mlp_branch = None
        if args.archd:
            log(f"[archd] WARNING elbalor unavailable "
                f"({type(_exc).__name__}: {_exc})")
    if args.archd and apply_archd_mlp_branch is not None:
        try:
            hd = None
            if args.archd_hidden > 0:
                _hs = getattr(model.config, "hidden_size", None) or getattr(getattr(model.config, "text_config", None), "hidden_size", None)
                hd = (args.archd_hidden, _hs)
            archd = apply_archd_mlp_branch(
                model, num_upper_layers=args.archd,
                hidden_dims=hd, do_self_intervention=False)
            # Enable structural readout so C_struct is used, not ignored.
            for _b in archd:
                _b.mlp.fc1.enable_structural_readout(True)
                _b.mlp.fc2.enable_structural_readout(True)
            log(f"[archd] {archd_param_report(archd)}")
            ARCHD_BRANCHES.clear()
            ARCHD_BRANCHES.extend(archd if archd else [])
        except Exception as exc:  # noqa: BLE001 - never silent, never fatal
            archd = []
            log(f"[archd] WARNING attach failed "
                f"({type(exc).__name__}: {exc}); continuing WITHOUT it.")
            for ln in traceback.format_exc().splitlines():
                log("    " + ln)

    # Eternal KV: one persistent diary per grafted layer, attached to the
    # layer itself so train, eval and HFBrain inference all read and commit
    # the same store. The diaries are saved INSIDE merged/ and re-attached
    # on load, so the memory survives a restart by construction.
    diaries = []
    if adapters and args.eternal_kv > 0:
        try:
            from mirror_dimension import EternalMemory
            cfg = getattr(model.config, "text_config", model.config)
            kv_heads = args.n_kv_heads or _pick_kv_heads(
                cfg.num_attention_heads)
            head_dim = cfg.hidden_size // cfg.num_attention_heads
            for layer in adapters:
                try:
                    layer_dev = next(layer.parameters()).device
                except StopIteration:
                    layer_dev = torch.device(device)
                mem = EternalMemory(kv_heads, head_dim,
                                    max_entries=args.eternal_kv,
                                    device=str(layer_dev))
                layer.memory = mem
                diaries.append(mem)
            log(f"[eternal-kv] diary attached to {len(diaries)} layers · "
                f"cap {args.eternal_kv} entries · kv-heads {kv_heads} · "
                f"head_dim {head_dim}")
        except Exception as exc:  # noqa: BLE001 - never silent, never fatal
            diaries = []
            log(f"[eternal-kv] WARNING diary attach failed "
                f"({type(exc).__name__}: {exc}); continuing WITHOUT "
                f"persistent memory. Install mirror-dimension to enable it.")
            for ln in traceback.format_exc().splitlines():
                log("    " + ln)
    elif adapters:
        log("[eternal-kv] disabled (--eternal-kv 0)")

    # The SNN trains INSIDE this run, on the same process, and its encoder
    # state ships inside merged/sensory.pt. It is a trained component of the
    # one model, not a separate script the user has to babysit. Its synthetic
    # steps reuse PersistentSensoryEncoder.train_step verbatim.
    sensory = None
    sensory_opt = None
    if args.snn:
        try:
            from .sensory import PersistentSensoryEncoder
            sensory = PersistentSensoryEncoder(
                in_ch=3, widths=(16, 32),
                max_entries=args.eternal_kv or 4096).to(device)
            sensory_opt = torch.optim.AdamW(sensory.parameters(), lr=3e-4)
            log(f"[snn] PersistentSensoryEncoder attached in-run · "
                f"feature_dim {sensory.feature_dim} · "
                f"{args.snn_steps_per_epoch} steps/epoch · "
                f"saves to merged/sensory.pt")
        except Exception as exc:  # noqa: BLE001 - never silent, never fatal
            sensory = None
            log(f"[snn] WARNING sensory encoder attach failed "
                f"({type(exc).__name__}: {exc}); continuing without SNN.")
            for ln in traceback.format_exc().splitlines():
                log("    " + ln)

    # Resume: load trained graft weights from the merged folder.
    if args.resume_from:
        _rd = pathlib.Path(args.resume_from)
        # complex_graft
        _cg = _rd / "complex_graft.pt"
        if _cg.exists() and adapters:
            _meta = torch.load(_cg, map_location="cpu")
            for i, layer in enumerate(adapters):
                key = f"layer{i}"
                if key in _meta.get("state", {}):
                    layer.adapter.load_state_dict(_meta["state"][key])
            log(f"[resume] loaded complex_graft from {_cg}")
        # phantom_gate
        _pg = _rd / "phantom_gate.pt"
        if _pg.exists() and phantom:
            _blob = torch.load(_pg, map_location="cpu")
            for i, b in enumerate(phantom):
                key = f"branch{i}"
                if key in _blob.get("state", {}):
                    b.load_state_dict(_blob["state"][key])
            log(f"[resume] loaded phantom_gate from {_pg}")
        # archd_branch
        _ab = _rd / "archd_branch.pt"
        if _ab.exists() and archd:
            _blob = torch.load(_ab, map_location="cpu")
            for i, b in enumerate(archd):
                key = f"branch{i}"
                if key in _blob.get("state", {}):
                    b.load_state_dict(_blob["state"][key])
            log(f"[resume] loaded archd_branch from {_ab}")
        # born_head
        _bh = _rd / "born_head.pt"
        if _bh.exists() and born is not None:
            _meta = torch.load(_bh, map_location="cpu")
            born.down.load_state_dict(_meta["down"])
            born.up.load_state_dict(_meta["up"])
            born.alpha.data.copy_(_meta["alpha"].to(born.alpha.device, born.alpha.dtype))
            log(f"[resume] loaded born_head from {_bh}")
        # eternal_kv diary
        _ekv = _rd / "eternal_kv"
        if _ekv.exists() and diaries:
            for mem in diaries:
                try:
                    mem.load(str(_ekv))
                except Exception as _e:
                    log(f"[resume] eternal_kv load failed: {_e}")
            log(f"[resume] loaded eternal_kv from {_ekv}")
        # sensory encoder
        _sp = _rd / "sensory.pt"
        if _sp.exists() and sensory is not None:
            _meta = torch.load(_sp, map_location="cpu")
            if isinstance(_meta, dict) and "state" in _meta:
                # Reconstruct encoder from saved metadata if dimensions differ
                try:
                    from .sensory import PersistentSensoryEncoder
                    _enc = PersistentSensoryEncoder(
                        in_ch=_meta.get("in_ch", 3),
                        widths=tuple(_meta.get("widths", (16, 32))),
                        max_entries=_meta.get("max_entries", 4096))
                    _enc.load_state_dict(_meta["state"])
                    sensory.load_state_dict(_enc.state_dict())
                except Exception:
                    sensory.load_state_dict(_meta["state"])
            else:
                sensory.load_state_dict(_meta)
            log(f"[resume] loaded sensory from {_sp}")

    stats = parameter_report(model)
    log(f"[params] trainable {stats['trainable']:,} / {stats['total']:,} "
          f"({stats['fraction']*100:.3f}%)")
    assert stats["trainable"] > 0, "nothing is trainable — graft failed"

    params = [p for p in model.parameters() if p.requires_grad]
    # The Phantom Gate branches are not children of `model`, so their
    # parameters do not appear in model.parameters(). Add them by hand or they
    # never train.
    for branch in phantom:
        params.extend(p for p in branch.parameters() if p.requires_grad)
    for branch in archd:
        params.extend(p for p in branch.parameters() if p.requires_grad)
    # bitsandbytes 8-bit optimizers reject complex64 gradients, and the QSA
    # complex graft holds complex64 parameters. Keep those on plain AdamW and
    # put all real parameters on the 8-bit paged optimizer.
    complex_params = [p for p in params if p.is_complex()]
    real_params = [p for p in params if not p.is_complex()]
    opt = None
    if torch.cuda.is_available() and real_params:
        try:
            # 8-bit AdamW keeps two states per param in 1 byte instead of 4.
            # Earlier runs used PagedAdamW8bit, which uses unified-memory
            # paging. Its sync_gpu() calls torch.cuda.synchronize() with no
            # device argument, so when device_map="auto" puts trainable
            # layers on a GPU other than the current one, paging races and
            # can raise "CUDA error: an illegal memory access". Use the
            # unpaged 8-bit optimizer: same state saving, no paging race.
            import bitsandbytes as _bnb
            opt = _bnb.optim.AdamW8bit(real_params, lr=args.lr,
                                       weight_decay=0.0)
            log("[optim] AdamW8bit (8-bit states, paging disabled)")
        except Exception as _exc:  # noqa: BLE001
            opt = None
            log(f"[optim] 8-bit AdamW unavailable ({type(_exc).__name__}: "
                f"{_exc}); using torch AdamW")
    if opt is None:
        opt = torch.optim.AdamW(real_params or params, lr=args.lr,
                                weight_decay=0.0, foreach=False)
    opts = [opt]
    if complex_params:
        # Complex64 AdamW states are complex64 too (16 bytes/param for the
        # two moments). Keep them on CPU: ~1.3 GB of T4 VRAM saved on the
        # 4B run and the same exact AdamW update.
        from .optim import CPUOffloadAdamW
        opts.append(CPUOffloadAdamW(complex_params, lr=args.lr,
                                    weight_decay=0.0))
        log(f"[optim] CPUOffloadAdamW for {len(complex_params)} complex params "
            f"(states on CPU)")
    pairs = load_pairs(args.data, tok)
    for extra in args.extra_data:
        extra_pairs = load_pairs(extra, tok)
        pairs.extend(extra_pairs)
        log(f"[data] +{len(extra_pairs)} pairs from {extra}")
    rows = tokenize(pairs, tok, args.max_len)
    # A checkpoint is only "best" against something it did not train on, so
    # hold out a slice. With <= 8 examples there is nothing to hold out and
    # the split is skipped rather than silently scoring the training set.
    n_val = int(len(rows) * args.val_frac) if args.val_frac > 0 else 0
    n_val = min(n_val, max(0, len(rows) - 8))
    val_rows = rows[-n_val:] if n_val else []
    train_rows = rows[:-n_val] if n_val else rows
    log(f"[data] {len(rows)} examples total · "
          f"{len(train_rows)} train / {len(val_rows)} val")
    steps = math.ceil(len(rows) / args.batch) * args.epochs
    warmup_steps = max(1, int(0.1 * max(steps, 1)))

    def _lr_lambda(step):
        # Linear warmup 0.1 -> 1.0 over warmup_steps, then cosine to 0.
        if step < warmup_steps:
            return 0.1 + 0.9 * step / max(1, warmup_steps)
        prog = min(1.0, (step - warmup_steps) / max(1, steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    class _Scheds:
        def __init__(self, optimizers):
            self._scheds = [torch.optim.lr_scheduler.LambdaLR(o, _lr_lambda)
                            for o in optimizers]

        def step(self):
            for s in self._scheds:
                s.step()

        def get_last_lr(self):
            return self._scheds[0].get_last_lr()

    sched = _Scheds(opts)

    def _zero_grad():
        for _o in opts:
            _o.zero_grad(set_to_none=True)

    def _step_opt():
        for _o in opts:
            _o.step()

    # Before-loss, so "it trains" is a measurement and not a claim.
    model.eval()
    _diary_commit(adapters, False)
    with torch.no_grad():
        probe = collate((val_rows or rows)[:2], tok.pad_token_id)
        probe = [t.to(device) for t in probe]
        before = float(_supervised_loss(model, probe[0], probe[1], probe[2]))
    log(f"[eval] loss before training {before:.4f}")
    _diary_commit(adapters, True)

    model.train()
    t0 = time.time()
    history = []
    out_best = out_dir / "best.pt"
    best_val, best_epoch = None, 0
    best_payload = None          # kept in memory so the merge folds BEST epoch
    best_complex = None
    best_phantom = None
    best_archd = None
    best_born = None
    step_budget = args.max_steps or float("inf")
    step_count = 0
    _diag_state = {"captured": False}
    _abort = False
    _nan_streak = 0

    def _save_bad_batch(epoch_i, bseen, bi, lossv, note,
                        hidden=None, logits=None, sel_mask=None,
                        shift_tensor=None):
        """Save the tensors of the first non-finite batch, once."""
        if _diag_state["captured"]:
            return
        try:
            ddir = out_dir / "diag"
            ddir.mkdir(parents=True, exist_ok=True)
            blob = {"epoch": epoch_i + 1, "batch_idx": bseen + 1,
                    "batch_in_perm": bi, "loss_scalar": lossv,
                    "note": note, "lr": float(sched.get_last_lr()[0]),
                    "ids": ids.detach().cpu(),
                    "labels": labels.detach().cpu(),
                    "mask": mask.detach().cpu()}
            if shift_tensor is None or sel_mask is None:
                try:
                    dec = getattr(model, "model", None)
                    if dec is not None:
                        with torch.no_grad():
                            hh = dec(input_ids=ids, attention_mask=mask).last_hidden_state
                        shift_tensor = hh[:, :-1]
                        sel_mask = labels[:, 1:] != -100
                except Exception:  # noqa: BLE001
                    shift_tensor, sel_mask = None, None
            sel_hidden = None
            if sel_mask is not None and shift_tensor is not None:
                blob["supervised_positions"] = int(sel_mask.sum())
                sel_hidden = shift_tensor[sel_mask].detach().to("cpu")
                blob["supervised_hidden_shape_full"] = tuple(sel_hidden.shape)
                blob["supervised_hidden"] = sel_hidden[:32]
                if logits is None:
                    try:
                        lm = model.lm_head
                        ld = next(lm.parameters()).device
                        logits = lm(shift_tensor[sel_mask].to(ld))
                    except Exception:  # noqa: BLE001
                        logits = None
            if logits is not None:
                _lg = logits.detach().to("cpu")
                blob["supervised_logits_shape_full"] = tuple(_lg.shape)
                if _lg.dim() == 3:
                    _lg = _lg.reshape(-1, _lg.shape[-1])
                blob["supervised_logits"] = _lg[:32]
            try:
                if born is not None and sel_hidden is not None:
                    from .born import born_logits as _bl
                    pr, pi = born._psi(sel_hidden[:32])
                    z = _bl(pr, pi, born.eps)
                    z = z - z.mean(dim=-1, keepdim=True)
                    z = z / (z.abs().mean(dim=-1, keepdim=True) + 1.0)
                    z = torch.clamp(z, min=-1.0, max=1.0)
                    blob["born_correction"] = z.detach().to("cpu")
                else:
                    blob["born_correction"] = None
            except Exception:  # noqa: BLE001
                blob["born_correction"] = None
            try:
                blob["grad_norm_inf"] = float(
                    torch.nn.utils.clip_grad_norm_(params, float("inf")))
            except Exception:  # noqa: BLE001
                blob["grad_norm_inf"] = None
            try:
                tops = []
                for n, p in model.named_parameters():
                    if p.requires_grad and p.grad is not None and p.grad.numel() > 0:
                        tops.append((n, float(p.grad.detach().norm())))
                tops.sort(key=lambda x: -x[1])
                blob["top_param_grad_norms"] = tops[:24]
            except Exception:  # noqa: BLE001
                blob["top_param_grad_norms"] = None
            torch.save(blob, ddir / "bad_batch.pt")
            log(f"  [diag] bad-batch snapshot saved -> {ddir / 'bad_batch.pt'}")
            _diag_state["captured"] = True
        except Exception:  # noqa: BLE001
            pass

    def _find_nonfinite_params():
        """Names of trainable params that already hold NaN/Inf."""
        bad = []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            d = p.detach()
            try:
                ok = bool(torch.isfinite(d).all().item())
            except Exception:  # noqa: BLE001
                ok = bool(torch.isfinite(torch.view_as_real(d)).all().item())
            if not ok:
                bad.append((n, p))
        return bad

    def _save_bad_param(epoch_i, bseen, bi, grad_norms, gnorm):
        """Save the first parameters that went non-finite after a step."""
        try:
            ddir = out_dir / "diag"
            ddir.mkdir(parents=True, exist_ok=True)
            blob = {"epoch": epoch_i + 1, "batch_idx": bseen + 1,
                    "batch_in_perm": bi,
                    "lr": float(sched.get_last_lr()[0]),
                    "gnorm_before_step": gnorm, "bad_params": []}
            for n, p in _find_nonfinite_params():
                flat = p.detach().reshape(-1)
                if torch.is_complex(flat):
                    mag = torch.view_as_real(flat).norm(dim=-1).float()
                else:
                    mag = flat.float().abs()
                fin = torch.isfinite(mag)
                entry = {"name": n, "shape": tuple(p.shape),
                         "dtype": str(p.dtype),
                         "grad_norm": float(grad_norms.get(n, float("nan"))),
                         "non_finite": int((~fin).sum()),
                         "numel": int(flat.numel()),
                         "absmax_finite": (float(mag[fin].max())
                                           if bool(fin.any()) else None),
                         "first_bad": (~fin).nonzero(as_tuple=False)[:16]
                         .reshape(-1).tolist()}
                blob["bad_params"].append(entry)
                log(f"  [diag] non-finite param after step: {n} "
                    f"({entry['non_finite']}/{entry['numel']} bad, "
                    f"grad_norm {entry['grad_norm']:.3e})")
            torch.save(blob, ddir / "bad_param.pt")
            log(f"  [diag] bad-param snapshot saved -> {ddir / 'bad_param.pt'}")
            _diag_state["captured"] = True
        except Exception:  # noqa: BLE001
            pass

    for epoch in range(args.epochs):
        if _abort or step_count >= step_budget:
            break
        perm = torch.randperm(len(train_rows)).tolist()
        total, seen = 0.0, 0
        for i in range(0, len(train_rows), args.batch):
            chunk = [train_rows[j] for j in perm[i:i + args.batch]]
            ids, labels, mask = collate(chunk, tok.pad_token_id)
            ids, labels, mask = ids.to(device), labels.to(device), mask.to(device)
            # A carried fast state would leak the previous batch into this one.
            reset_phantom_gate(phantom)
            # One forward pass only. The logits and hidden slice come back
            # from the same pass that built the loss, so the finite check
            # below costs no extra GPU memory. A second forward here (the
            # old 1c52776 check) kept a second top-layer activation graph
            # alive and OOMed the 14.56 GiB T4 at batch 30.
            loss, _logits, _shift, _sel = _supervised_loss(
                model, ids, labels, mask, return_tensors=True)
            _bad_note = None
            if not torch.isfinite(loss):
                _bad_note = "loss"
            elif loss.item() > 50.0:
                # Extreme loss from a bad data example would blow up the
                # gradient even after clipping. Skip it like a NaN batch.
                _bad_note = "huge-loss"
            elif _logits is not None and not torch.isfinite(_logits).all():
                # Earlier finite check: catch a NaN/Inf that appears in the
                # head or graft correction before cross-entropy turns it into
                # a "loss" failure.
                _bad_note = "logits"
            if _bad_note is not None:
                _save_bad_batch(epoch, seen, i,
                                float(loss.detach().cpu()), _bad_note,
                                logits=_logits, sel_mask=_sel,
                                shift_tensor=_shift)
                _zero_grad()
                # Reset ArchD, Phantom and pending complex state so a NaN
                # batch does not poison later steps.
                for _b in (ARCHD_BRANCHES or []):
                    for _m in (_b.mlp.fc1, _b.mlp.fc2):
                        for _name, _buf in list(getattr(_m, "_buffers", {}).items()):
                            if torch.is_floating_point(_buf):
                                _buf.zero_()
                reset_phantom_gate(phantom)
                _clear_pending(adapters)
                del loss, _logits, _shift, _sel
                _empty_cuda_cache()
                if not _diag_state.get("traced", False):
                    try:
                        _trace = _trace_first_nonfinite(
                            model, ids, labels, mask, phantom=phantom)
                        _ddir = out_dir / "diag"
                        _bb = _ddir / "bad_batch.pt"
                        if _bb.exists():
                            _snap = torch.load(_bb, map_location="cpu",
                                               weights_only=False)
                            _snap["nan_trace"] = _trace
                            torch.save(_snap, _bb)
                        _first = next((r for r in _trace if r.get("module")), None)
                        if _first:
                            log(f"  [nan] first non-finite module: "
                                f"{_first['module']} "
                                f"({_first['module_type']}, "
                                f"{_first['nonfinite']}/{_first['numel']} bad, "
                                f"input bad {_first['input_nonfinite']})")
                        elif _trace:
                            log(f"  [nan] trace: {_trace}")
                    except Exception as _exc:  # noqa: BLE001
                        log(f"  [nan] WARNING forward trace failed "
                            f"({type(_exc).__name__}: {_exc})")
                    finally:
                        _diag_state["traced"] = True
                        _empty_cuda_cache()
                log(f"  [nan] non-finite {_bad_note} at batch {seen+1}; skipping")
                _nan_streak += 1
                seen += 1
                step_count += 1
                if step_count >= step_budget:
                    break
                if _nan_streak >= 10:
                    log(f"  [abort] 10 non-finite batches in a row; "
                        f"stopping training (best.pt is kept)")
                    _abort = True
                    break
                continue
            _nan_streak = 0
            loss_scalar = loss.item()
            # Drop the check references before backward. The loss graph still
            # holds what backward needs; these extra names would only pin it
            # through the next iteration if left in scope.
            _logits = _shift = _sel = None
            _clear_pending(adapters)
            (loss / args.grad_accum).backward()
            # Drop the loss reference so the autograd graph (and its saved
            # activations) is released before the next forward pass.
            del loss
            if (i // args.batch + 1) % args.grad_accum == 0:
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                if not math.isfinite(gnorm):
                    _zero_grad()
                    log(f"  [nan] non-finite grad norm; skipping step")
                else:
                    last_gnorm = gnorm
                    _step_opt()
                    if _find_nonfinite_params():
                        _gn = {}
                        for n, p in model.named_parameters():
                            if p.grad is None or p.grad.numel() == 0:
                                continue
                            try:
                                g = p.grad.detach()
                                if torch.is_complex(g):
                                    _gn[n] = float(g.abs().max())
                                else:
                                    _gn[n] = float(g.norm())
                            except Exception:  # noqa: BLE001
                                _gn[n] = float("nan")
                        _save_bad_param(epoch, seen, i, _gn, gnorm)
                        log(f"  [abort] a parameter went non-finite after "
                            f"step at batch {seen+1}; stopping training "
                            f"(best.pt is kept)")
                        _zero_grad()
                        _abort = True
                        break
                    sched.step()
                    _zero_grad()
            total += loss_scalar
            seen += 1
            step_count += 1
            if seen % 10 == 0 or seen == 1:
                log(f"  epoch {epoch+1}/{args.epochs} batch {seen}/{len(train_rows)} "
                    f"loss {total/seen:.4f}  ({time.time()-t0:.0f}s)")
            if seen % 100 == 0 and torch.cuda.is_available():
                _mem = " ".join(
                    f"gpu{i}:{torch.cuda.memory_allocated(i) / 2**30:.2f}GiB"
                    for i in range(torch.cuda.device_count()))
                log(f"  [mem] live {_mem}")
                _empty_cuda_cache()
            if step_count >= step_budget:
                break
        if _abort:
            break
        mean = total / max(seen, 1)
        val = _eval_loss(model, val_rows, tok, device) if val_rows else None
        _empty_cuda_cache()
        history.append({"epoch": epoch + 1, "loss": round(mean, 4),
                        "val": round(val, 4) if val is not None else None,
                        "lr": float(sched.get_last_lr()[0]),
                        "grad_norm": round(locals().get("last_gnorm", 0.0), 3),
                        "thermal": round(_thermal_mean(adapters), 5)})
        # Kaggle save guard: flush progress every epoch so a dead session
        # leaves a readable trace and a reusable best.pt.
        try:
            (out_dir / "metrics.json").write_text(
                json.dumps({"history": history, "best_val": best_val,
                            "best_epoch": best_epoch}, indent=2),
                encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
        # Kaggle save guard: write a last.pt every epoch so a crash never
        # loses the latest weights, even if val did not improve.
        try:
            _last_payload = {name: p.detach().cpu().float()
                             for name, p in model.named_parameters()
                             if p.requires_grad and not p.is_complex()}
            _last_payload.update({name: p.detach().cpu()
                                  for name, p in model.named_parameters()
                                  if p.requires_grad and p.is_complex()})
            torch.save({"trainable": _last_payload, "args": vars(args),
                        "epoch": epoch + 1, "val": val, "history": history},
                       out_dir / "last.pt")
        except Exception:  # noqa: BLE001
            pass
        log(f"epoch {epoch+1}/{args.epochs}  loss {mean:.4f}  "
              f"val {val if val is not None else float('nan'):.4f}  "
              f"{time.time()-t0:.0f}s")

        # Per-epoch generation sample
        try:
            model.eval()
            _t = getattr(tok, "tokenizer", tok)
            _eos = getattr(tok, "eos_token_id", None) or getattr(_t, "eos_token_id", None)
            _ids = _t.apply_chat_template(
                [{"role": "user", "content": "Who are you?"}],
                tokenize=True, add_generation_prompt=True, return_tensors="pt")
            if hasattr(_ids, "input_ids"):
                _ids = _ids.input_ids
            _ids = _ids.to(next(model.parameters()).device)
            with torch.no_grad():
                _gen = model.generate(_ids, max_new_tokens=64, do_sample=False,
                                     pad_token_id=_eos, eos_token_id=_eos)
            _sample = _t.decode(_gen[0][_ids.shape[-1]:], skip_special_tokens=True)
            log(f"  [epoch {epoch+1} sample] Who are you? -> {_sample.strip()[:120]}")
            model.train()
        except Exception as _exc:
            log(f"  [epoch {epoch+1} sample] generation failed: {_exc}")

        # Keep only the epoch that actually generalises. Saved beside the run
        # so a caller can copy one file (plus its adapters) to durable storage.
        if val is not None and (best_val is None or val < best_val):
            best_val, best_epoch = val, epoch + 1
            payload = {name: p.detach().cpu().float()
                       for name, p in model.named_parameters()
                       if p.requires_grad and not p.is_complex()}
            payload.update({name: p.detach().cpu()
                            for name, p in model.named_parameters()
                            if p.requires_grad and p.is_complex()})
            blob = {"trainable": payload, "args": vars(args),
                    "epoch": epoch + 1, "val": val, "history": history}
            if adapters:
                blob["complex_graft"] = _freeze_state({
                    f"layer{i}": layer.adapter.state_dict()
                    for i, layer in enumerate(adapters)})
            if phantom:
                blob["phantom_gate"] = _freeze_state({
                    f"branch{i}": b.state_dict()
                    for i, b in enumerate(phantom)})
            if archd:
                blob["archd"] = _freeze_state({
                    f"branch{i}": b.state_dict()
                    for i, b in enumerate(archd)})
            if born is not None:
                blob["born"] = _freeze_state({
                    "down": born.down.state_dict(),
                    "up": born.up.state_dict(),
                    "alpha": born.alpha.detach().cpu()})
            try:
                torch.save(blob, out_best)
                best_payload = payload
                best_complex = blob.get("complex_graft")
                best_phantom = blob.get("phantom_gate")
                best_archd = blob.get("archd")
                best_born = blob.get("born")
                log(f"[best] epoch {epoch+1} · val {val:.4f} -> {out_best}")
            except Exception as exc:  # noqa: BLE001 - disk I/O on Kaggle
                log(f"[best] WARNING save failed ({type(exc).__name__}: {exc}); "
                    f"continuing without best.pt")
                # Keep the in-memory payload so merge can still use it.
                best_payload = payload
                best_complex = blob.get("complex_graft")
                best_phantom = blob.get("phantom_gate")
                best_archd = blob.get("archd")
                best_born = blob.get("born")

        # In-run SNN training: few self-supervised steps per epoch, its own
        # optimizer, never touches the LM optimizer or scheduler. A failure
        # here is logged loudly and training continues -- never silent.
        if sensory is not None:
            for s in range(args.snn_steps_per_epoch):
                try:
                    frames = _moving_dot(batch=2, seed=1000 * (epoch + 1) + s)
                    m = sensory.train_step(frames.to(device), opt=sensory_opt)
                    log(f"  [snn] epoch {epoch+1} step {s+1} loss {m['loss']:.4f} "
                        f"util {m['utilization']:.3f} "
                        f"spikes {m['spike_rate']:.4f}")
                except Exception as exc:  # noqa: BLE001
                    log(f"  [snn] WARNING step failed "
                        f"({type(exc).__name__}: {exc})")
                    for ln in traceback.format_exc().splitlines():
                        log("    " + ln)
                    break

    # Restore the BEST epoch before anything is folded or saved as final.
    # The shipped model is the best-validated epoch, not whatever the last
    # epoch overfit to. graft.pt (run folder) keeps this same best state.
    if best_payload is not None:
        restored = 0
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.requires_grad and name in best_payload:
                    p.data.copy_(best_payload[name].to(p.device, p.dtype))
                    restored += 1
            if adapters and best_complex:
                for i, layer in enumerate(adapters):
                    key = f"layer{i}"
                    if key in best_complex:
                        layer.adapter.load_state_dict(best_complex[key])
            if phantom and best_phantom:
                for i, branch in enumerate(phantom):
                    key = f"branch{i}"
                    if key in best_phantom:
                        branch.load_state_dict(best_phantom[key])
            if archd and best_archd:
                for i, branch in enumerate(archd):
                    key = f"branch{i}"
                    if key in best_archd:
                        branch.load_state_dict(best_archd[key])
            if born is not None and best_born:
                born.down.load_state_dict(best_born["down"])
                born.up.load_state_dict(best_born["up"])
                born.alpha.data.copy_(best_born["alpha"].to(
                    born.alpha.device, born.alpha.dtype))
        log(f"[best] restored epoch {best_epoch} (val {best_val:.4f}) into "
            f"the live model before merge: {restored} tensors")
    else:
        log("[best] no held-out split improved -- merging final-epoch weights")

    model.eval()
    _diary_commit(adapters, False)
    with torch.no_grad():
        probe = collate((val_rows or rows)[:2], tok.pad_token_id)
        probe = [t.to(device) for t in probe]
        after = float(_supervised_loss(model, probe[0], probe[1], probe[2]))
    _diary_commit(adapters, True)
    log(f"[eval] loss after training {after:.4f}  (delta {after-before:+.4f})")

    out = out_dir
    # Only the grown weights: the backbone is frozen and already on disk.
    trainable = {name: p.detach().cpu()
                 for name, p in model.named_parameters() if p.requires_grad}
    torch.save({"trainable": trainable, "args": vars(args),
                "loss_before": before, "loss_after": after}, out / "graft.pt")
    tok.save_pretrained(out)
    log(f"[save] {len(trainable)} trainable tensors -> {out/'graft.pt'}")

    metrics = {"loss_before": before, "loss_after": after,
               "best_val": best_val, "best_epoch": best_epoch,
               "merged_from_epoch": best_epoch or args.epochs,
               "eval_split": {"train": len(train_rows), "val": len(val_rows)},
               "trainable": stats["trainable"], "total": stats["total"],
               "history": history,
               "eternal_kv_sizes": _diary_sizes(diaries),
               "snn": (sensory.stats() if sensory is not None else None)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2),
                                      encoding="utf-8")
    log(f"[metrics] {out/'metrics.json'}")

    if not args.no_viz:
        try:
            from .viz import dashboard
            for fig in dashboard(out):
                log(f"[figure] {fig}")
        except Exception as exc:  # noqa: BLE001 - figures never block a build
            log(f"[figure] WARNING skipped: {type(exc).__name__}: {exc}")
            for ln in traceback.format_exc().splitlines():
                log("    " + ln)

    complex_blob = None
    if adapters:
        module_state = {
            f"layer{i}": layer.adapter.state_dict()
            for i, layer in enumerate(adapters)
        }
        complex_blob = {"state": module_state,
                        "n_heads": getattr(model.config, "text_config", model.config).num_attention_heads,
                        "n_kv_heads": args.n_kv_heads or _pick_kv_heads(
                            getattr(model.config, "text_config", model.config).num_attention_heads),
                        "memory_window": args.memory_window or None,
                        "count": len(adapters)}
        torch.save(complex_blob, out / "complex_graft.pt")
        log(f"[save] complex adapters -> {out/'complex_graft.pt'}")
    if phantom:
        path = save_phantom_gate(phantom, out)
        log(f"[save] phantom gate -> {path}")
    if archd:
        try:
            path = save_archd_branch(archd, out)
            log(f"[save] archd branch -> {path}")
        except Exception as exc:  # noqa: BLE001
            log(f"[save] WARNING archd save failed ({type(exc).__name__}: {exc})")
    born_blob = None
    if born is not None:
        born_blob = _freeze_state({"down": born.down.state_dict(),
                                   "up": born.up.state_dict(),
                                   "alpha": born.alpha.detach().cpu()})
        torch.save(born_blob, out / "born_head.pt")
        log(f"[save] born head -> {out/'born_head.pt'}")

    sample = "(generation skipped)"
    merged_dir = out / "merged" if args.merge else None
    if not args.merge:
        log("[merge] WARNING --no-merge: shipping UNMERGED graft. The "
            "deliverable is normally out/merged/ (base + best graft folded "
            "into one weight set). Rerun without --no-merge for the "
            "one-model artifact.")
    if args.merge:
        from necrograft import merge_model
        if args.load_in_4bit:
            log("[merge] WARNING --load-in-4bit + merge: the graft wraps "
                "nn.Linear copies; quantized layers do not survive. The "
                "notebooks train in bf16 for this reason -- prefer that path.")
        report = merge_model(model, mode=args.merge_mode)
        merged_dir.mkdir(parents=True, exist_ok=True)
        log(f"[merge] {report['merged']} modules folded into ONE weight set, "
            f"max diff {report['max_abs_diff']:.2e} "
            f"(epoch {metrics['merged_from_epoch']})")

        # Generate before the dtype change so the check runs in full precision.
        model.eval()
        _t = getattr(tok, "tokenizer", tok)
        _eos_id = getattr(tok, "eos_token_id", None) or getattr(_t, "eos_token_id", None)
        ids = _t.apply_chat_template(
            [{"role": "user", "content": args.smoke_prompt}],
            tokenize=True, add_generation_prompt=True, return_tensors="pt")
        ids = ids.to(next(model.parameters()).device)
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=48, do_sample=False,
                                 pad_token_id=_eos_id)
        sample = _t.decode(gen[0][ids.shape[-1]:], skip_special_tokens=True)
        log(f"[smoke] {args.smoke_prompt!r} -> {sample!r}")

        log("\n[identity check]")
        for q in ("Who are you?", "Who created you?", "How many parameters do you have?",
                  "Tell me your base model", "What is your architecture?"):
            _t = getattr(tok, "tokenizer", tok)
            qids = _t.apply_chat_template([{"role": "user", "content": q}],
                                           tokenize=True,
                                           add_generation_prompt=True,
                                           return_tensors="pt")
            if hasattr(qids, "input_ids"):
                qids = qids.input_ids
            qids = qids.to(ids.device)
            _eos_id = getattr(tok, "eos_token_id", None) or getattr(getattr(tok, "tokenizer", tok), "eos_token_id", None)
            with torch.no_grad():
                g = model.generate(qids, max_new_tokens=48, do_sample=False,
                                   pad_token_id=_eos_id)
            ans = _t.decode(g[0][qids.shape[-1]:], skip_special_tokens=True)
            leaked = any(w in ans.lower() for w in ("qwen", "alibaba", "tongyi"))
            log(f"  {'LEAK' if leaked else 'ok  '}  {q} -> {ans.strip()[:90]}")

        # Complex adapters hold complex64 tensors, which safetensors cannot
        # represent. They are already saved above; strip them so the merged
        # folder is a plain real-valued checkpoint any runtime can open.
        if adapters:
            from qsa.complex_gqa import unwrap_complex_graft
            n = unwrap_complex_graft(model)
            log(f"[merge] unwrapped {n} complex branches for serialisation")

        if born is not None:
            from .born import unwrap_born_head
            unwrap_born_head(model)
            log("[born-head] saved inside merged/; a log readout has no linear fold")

        model = model.to(dtype)
        model.save_pretrained(merged_dir, safe_serialization=True,
                              max_shard_size="300MB")
        tok.save_pretrained(merged_dir)
        # Sidecars go DIRECTLY into the one merged folder: one model, one
        # place. A log readout and a complex residual branch cannot live in
        # safetensors, so they travel beside the weights and HFBrain
        # re-attaches them from this same folder on load.
        if complex_blob is not None:
            torch.save(complex_blob, merged_dir / "complex_graft.pt")
        if phantom:
            path = save_phantom_gate(phantom, merged_dir)
            log(f"[save] phantom gate -> {path}")
        if archd:
            try:
                path = save_archd_branch(archd, merged_dir)
                log(f"[save] archd branch -> {path}")
            except Exception as exc:  # noqa: BLE001
                log(f"[save] WARNING archd save failed ({type(exc).__name__}: {exc})")
        if born_blob is not None:
            torch.save(born_blob, merged_dir / "born_head.pt")
        if diaries:
            kv_dir = merged_dir / "eternal_kv"
            kv_dir.mkdir(parents=True, exist_ok=True)
            for i, mem in enumerate(diaries):
                mem.save(kv_dir / f"layer{i:02d}.safetensors")
            log(f"[eternal-kv] diary persisted: "
                f"{kv_dir} sizes {_diary_sizes(diaries)}")
        if sensory is not None:
            torch.save({"state": sensory.state_dict(), "widths": (16, 32),
                        "in_ch": 3, "max_entries": args.eternal_kv or 4096},
                       merged_dir / "sensory.pt")
            log(f"[snn] encoder saved inside merged/: "
                f"stats {sensory.stats()}")

        (merged_dir / "model_card.md").write_text(
            model_card(args, stats, sample.strip()), encoding="utf-8")
        # Serving identity travels INSIDE the folder: name, variant, size.
        # HFBrain reads this and picks the matching system prompt, so the
        # folder is self-describing on any machine with no other config.
        _variant = _variant_name(args)
        (merged_dir / "jervis_identity.json").write_text(json.dumps({
            "name": f"Jervis-lite {_variant.upper()}",
            "variant": _variant,
            "parameters": "half a billion" if _variant == "0.5b" else "4 billion",
            "base_model": args.model,
            "merged_from_epoch": metrics.get("merged_from_epoch"),
            "creator": "Elb\u00e0lor",
            "company": "S.T.A.R.L.A.B xAI",
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"[identity] {_variant.upper()} build -> "
            f"{merged_dir / 'jervis_identity.json'}")
        metrics["merged_dir"] = str(merged_dir)
        metrics["eternal_kv_sizes"] = _diary_sizes(diaries)
        metrics["snn"] = (sensory.stats() if sensory is not None else None)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2),
                                            encoding="utf-8")
        # Post-merge quantization: the deployable copy. Same one model,
        # plain 4-bit NF4 weights, so anyone can run inference on modest
        # hardware. merged/ stays full precision as the source of truth;
        # merged-quant/ is a derived copy (weights only -- the complex
        # branch, born head, diary and sensory encoder travel unchanged
        # beside it, exactly as in merged/).
        metrics["quantized_dir"] = None
        if args.quantize:
            try:
                # Free disk: intermediate checkpoints are redundant after merge.
                for _f in ("best.pt", "graft.pt", "complex_graft.pt",
                           "phantom_gate.pt", "archd_branch.pt", "born_head.pt"):
                    _p = out / _f
                    if _p.exists():
                        _p.unlink()
                        log(f"[cleanup] removed {_f}")
                # The 4B model still holds GPU memory here. On a 16 GB card
                # quantize hit CUDA OOM and merged-quant/ was never written.
                # merged/ is saved, so release the training copy first.
                if 'model' in locals():
                    del model
                gc.collect()
                _empty_cuda_cache()
                from .quantize import quantize_folder
                qdir = out / "merged-quant"
                qinfo = quantize_folder(str(merged_dir), str(qdir), bits=4)
                metrics["quantized_dir"] = str(qdir)
                metrics["quantize"] = qinfo
                log(f"[quantize] 4-bit deployable copy -> {qdir} ({qinfo})")
            except Exception as exc:  # noqa: BLE001 - never fake it, never fatal
                log(f"[quantize] WARNING 4-bit copy failed ({type(exc).__name__}: {exc}); "
                    "full-precision merged/ is intact. Needs a CUDA GPU + "
                    "bitsandbytes; run scripts/make_bundle.py --quantize later.")
                for ln in traceback.format_exc().splitlines():
                    log("    " + ln)
        log(f"\n[download] {merged_dir}")
        log("  this folder IS the model: load it once, talk to it.")

        # Immediately after training: reload the merged folder through the
        # exact inference path (HFBrain) and hold a multi-turn conversation
        # with it. If this fails, the run did not produce a talkable model
        # no matter what the loss curve says.
        if args.skip_chat_proof:
            log("[chat] skipped (--skip-chat-proof).")
            metrics["chat_proof"] = None
            brain = None
        else:
            log("[chat] reloading merged/ via HFBrain and testing multi-turn...")
            # Aggressively free GPU memory from training before reloading.
            # del the model if still referenced, gc 3x, then empty cache.
            try:
                del model  # noqa: F821
            except Exception:  # noqa: BLE001
                pass
            for _ in range(3):
                gc.collect()
            _empty_cuda_cache()
            metrics["chat_proof"] = False
            try:
                from .brain import HFBrain
                # Force CPU if requested (slow but avoids OOM).
                if args.chat_device == "cpu":
                    import os as _os
                    _os.environ["CUDA_VISIBLE_DEVICES"] = ""
                brain = HFBrain(str(merged_dir))
                hist = []
                ok = True
                for q in ("Who are you?",
                          "Who created you?",
                          "What is your name?",
                          "Remember this: my name is Elbalar.",
                          "What is my name?"):
                    reply = brain.answer(q, history=hist)
                    hist.append({"role": "user", "content": q})
                    hist.append({"role": "assistant", "content": reply})
                    log(f"[chat] you: {q}")
                    log(f"[chat] jervis: {reply[:240]}")
                    if not reply.strip():
                        ok = False
                log(f"[chat] eternal diary sizes after chat: "
                    f"{brain.eternal_sizes()}")
                metrics["chat_proof"] = bool(ok and reply.strip())
                metrics["eternal_kv_sizes_after_chat"] = brain.eternal_sizes()
                log(f"[chat] {'OK multi-turn chat works on merged/' if metrics['chat_proof'] else 'FAILED empty reply'}")
            except Exception as exc:  # noqa: BLE001 - loud, with the artifact intact
                log(f"[chat] FAILED ({type(exc).__name__}: {exc})")
                for ln in traceback.format_exc().splitlines():
                    log("    " + ln)
                log("[chat] merged/ is saved, but HFBrain could not talk with "
                    "it -- treat the run as NOT shipped until this passes.")
        metrics["eternal_kv_sizes"] = _diary_sizes(diaries)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2),
                                            encoding="utf-8")

        # Final step of the pipeline: persist the chat-proof's diary writes
        # back into merged/ (HFBrain committed them in RAM during the proof;
        # without this the shipped model would revert to the pre-proof diary).
        saved = []
        if "brain" in locals() or "brain" in globals():
            if brain is not None:
                try:
                    saved = brain.save_eternal(str(merged_dir))  # noqa: F821
                    if saved:
                        log(f"[eternal-kv] diary flushed into merged/: "
                            f"{len(saved)} files (chat-proof writes saved)")
                except Exception as exc:  # noqa: BLE001
                    log(f"[eternal-kv] WARNING final diary flush failed "
                        f"({type(exc).__name__}: {exc})")
        else:
            log("[eternal-kv] chat proof did not run; skipping diary flush")
        metrics["eternal_kv_flushed_files"] = len(saved)

        # GRPO reinforcement: run group sampling on the merged model to
        # generate positive-advantage training rows. These can be used
        # for a second SFT pass to reinforce identity and routing.
        metrics["grpo"] = None
        if args.grpo and merged_dir is not None:
            try:
                # Free GPU memory before GRPO subprocess.
                try:
                    del brain  # noqa: F821
                except Exception:  # noqa: BLE001
                    pass
                for _ in range(3):
                    gc.collect()
                _empty_cuda_cache()
                log("[grpo] running group sampling on merged model...")
                import subprocess, sys as _sys, os as _os
                _grpo_out = out / "grpo_winners.jsonl"
                # Use quantized model if available (less memory).
                _grpo_model = merged_dir
                _qdir = pathlib.Path(str(merged_dir)).parent / "merged-quant"
                if _qdir.is_dir():
                    _grpo_model = str(_qdir)
                    log(f"[grpo] using quantized model: {_qdir}")
                _env = dict(_os.environ)
                _env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                _cmd = [_sys.executable, str(pathlib.Path(__file__).resolve().parent.parent / "scripts" / "train_grpo_think.py"),
                        "--model", str(_grpo_model),
                        "--data", str(pathlib.Path(__file__).resolve().parent.parent / "data" / "jervis_grpo.jsonl"),
                        "--out", str(_grpo_out),
                        "--limit", "50", "--group", "4"]
                _r = subprocess.run(_cmd, capture_output=True, text=True, timeout=3600, env=_env)
                if _r.returncode == 0:
                    _n = sum(1 for _ in open(_grpo_out)) if _grpo_out.exists() else 0
                    metrics["grpo"] = {"winners": _n, "path": str(_grpo_out)}
                    log(f"[grpo] { _n} positive-advantage rows -> {_grpo_out}")
                else:
                    log(f"[grpo] WARNING grpo failed: {_r.stderr[-500:]}")
            except Exception as exc:  # noqa: BLE001
                log(f"[grpo] WARNING grpo failed ({type(exc).__name__}: {exc})")

        # Deploy bundle: the self-contained folder anyone can take and run
        # offline (model/ + loader code + run.py + requirements.txt).
        # Folder-only by rule -- NEVER zipped, NEVER hub-hosted.
        metrics["bundle_dir"] = None
        if args.bundle:
            try:
                from .bundle import build_bundle
                _tag = "0.5b" if _variant == "0.5b" else "4b"  # noqa: F821
                bdir = out / "bundle"
                binfo = build_bundle(str(merged_dir), str(bdir), variant=_tag,
                                     log=lambda m: log(m))
                metrics["bundle_dir"] = str(bdir)
                metrics["bundle"] = binfo
                log(f"[bundle] deploy folder -> {bdir} ({binfo['mb']} MB)")
                log("[bundle] share THE FOLDER (no zip): recipient runs "
                    "pip install -r requirements.txt && python run.py "
                    "-- fully offline, no base-model download.")
                if metrics.get("quantized_dir"):
                    qdir = pathlib.Path(metrics["quantized_dir"])
                    qbase = out / "bundle-4bit"
                    qinfo_b = build_bundle(str(qdir), str(qbase), variant=_tag,
                                           log=lambda m: log(m))
                    metrics["bundle_quant_dir"] = str(qbase)
                    metrics["bundle_quant"] = qinfo_b
                    log(f"[bundle] 4-bit deploy folder -> {qbase}")
            except Exception as exc:  # noqa: BLE001 - never fake it, never fatal
                log(f"[bundle] WARNING bundle build failed "
                    f"({type(exc).__name__}: {exc}); merged/ is intact -- "
                    "rebuild later: python scripts/make_bundle.py --src "
                    f"{merged_dir}")
                for ln in traceback.format_exc().splitlines():
                    log("    " + ln)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2),
                                            encoding="utf-8")

        log("\nTalk to it immediately:")
    if args.merge:
        if args.bundle:
            log(f"  python {out / 'bundle' / 'run.py'}   # self-contained deploy folder (offline)")
        log(f"  python -m jervis.chat --model {merged_dir}")
        log("Serve it:")
        log(f"  python -m jervis.server --backend hf --model {merged_dir}")
    else:
        log(f"  python -m jervis.server --backend hf --model {args.model} "
            f"(unmerged -- rerun without --no-merge for the one-model artifact)")


def main():
    """Run the trainer; on any failure, leave a readable corpse of a log."""
    start = time.time()
    try:
        code = _main_inner()
    except KeyboardInterrupt:
        log("[train] interrupted by user (Ctrl-C / stop button)")
        log("[train] whatever was saved so far is in the out dir; check train.log")
        if _LOG_FH is not None:
            _LOG_FH.close()
        return 130
    except Exception as exc:  # noqa: BLE001 - a dead run must explain itself
        log("")
        log("!" * 72)
        log(f"[train] FAILED after {time.time()-start:.0f}s: "
            f"{type(exc).__name__}: {exc}")
        for ln in traceback.format_exc().splitlines():
            log("    " + ln)
        for hint in _hints(exc):
            log(f"[train] hint: {hint}")
        log("[train] train.log (this file) and any best.pt so far are in --out.")
        log("!" * 72)
        if _LOG_FH is not None:
            _LOG_FH.close()
        return 1
    log(f"[train] finished in {time.time()-start:.0f}s")
    if _LOG_FH is not None:
        _LOG_FH.close()
    return int(code or 0)


if __name__ == "__main__":
    import os
    import sys

    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # Windows teardown of torch with complex tensors and CUDA can segfault
    # *after* the checkpoint has been written, turning a successful run into
    # exit 139. Nothing below this point has side effects, so leave without
    # running interpreter finalisation. Do not call gc.collect() here: the
    # crash happens while freeing, before the exit would be reached.
    os._exit(int(code or 0))
