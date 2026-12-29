"""SFT-CMD: graft-only distillation with ground truth as target.

No generation. No scoring. No groups. Just:
  1. Freeze base model.
  2. Run base on prompt -> cache hidden states (no_grad).
  3. Run base on ground truth answer -> get target hidden states (no_grad).
  4. Run grafts on cached prompt hidden states (with_grad).
  5. MSE loss: graft(prompt_hs) vs graft(answer_hs).detach().
  6. Backward through grafts only.
  7. Causal memory writes as free side effects (no_grad inside neuron).

Causal memory (C_obs, C_do, C_struct) updates during every forward pass
as side effects, under no_grad. They are state, not weights.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import gc

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from jervis.persona import SYSTEM_PROMPT

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_rows(path):
    return [json.loads(ln) for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def disable_graft_hooks(model):
    saved = []
    for m in model.modules():
        if hasattr(m, "_forward_hooks") and m._forward_hooks:
            for key in list(m._forward_hooks.keys()):
                hook_fn = m._forward_hooks.pop(key)
                saved.append((m, hook_fn))
    return saved


def reenable_graft_hooks(saved):
    for m, hook_fn in saved:
        m.register_forward_hook(hook_fn)


def cache_hidden_states(model, tok, text, device):
    inputs = tok(text=text, return_tensors="pt").to(device)
    captured = {}
    hooks = []
    import torch.nn as _nn
    _found = []
    def _rec(m):
        if isinstance(m, _nn.ModuleList) and len(m) > 0:
            first = m[0]
            if (hasattr(first, "self_attn") or hasattr(first, "attention")
                    or hasattr(first, "mlp")):
                _found.append(m)
        for c in m.children():
            _rec(c)
    _rec(model)
    _layers = max(_found, key=lambda x: len(x)) if _found else None
    if _layers is not None:
        for i, layer in enumerate(_layers):
            def _hook(mod, inp, out, idx=i):
                h = out[0] if isinstance(out, tuple) else out
                captured[idx] = h.detach()
            hooks.append(layer.register_forward_hook(_hook))
    with torch.no_grad():
        model(**inputs)
    for h in hooks:
        h.remove()
    num_l = len(_layers) if _layers is not None else 0
    hidden_states = [None] * (num_l + 1)
    for idx, h in captured.items():
        hidden_states[idx + 1] = h
    if hidden_states[1] is not None:
        hidden_states[0] = hidden_states[1]
    hidden_states = tuple(h if h is not None else hidden_states[1] for h in hidden_states)
    return hidden_states


def reset_causal_memory(archd, phantom):
    """Reset causal memory buffers between examples (prevent cross-sample bleed)."""
    for branch in archd:
        for sub in (getattr(branch, "mlp", None),):
            if sub is None:
                continue
            for fc in (getattr(sub, "fc1", None), getattr(sub, "fc2", None)):
                if fc is None:
                    continue
                for name in ("C_obs_real", "C_obs_imag", "C_do_real", "C_do_imag",
                            "C_struct_real", "C_struct_imag", "C_domain_mean_real",
                            "C_domain_mean_imag", "C_domain_M2_real",
                            "C_domain_M2_imag", "C_domain_count"):
                    buf = getattr(fc, name, None)
                    if buf is not None and hasattr(buf, "zero_"):
                        buf.zero_()
    for branch in phantom:
        if hasattr(branch, "reset"):
            branch.reset()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--data", default=str(ROOT / "data" / "jervis_cmd_merged.jsonl"))
    ap.add_argument("--out", default="/kaggle/working/jervis-cmd-sft")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    args = ap.parse_args()

    from jervis.brain import build_brain
    _model = args.model or "Qwen/Qwen3-VL-4B-Instruct"
    _p = pathlib.Path(_model)
    _lfo = _p.is_dir() and (_p / "config.json").exists()
    brain, desc = build_brain("hf" if _model else "auto", _model, local_files_only=_lfo, quantize_base=True, offload_grafts=False)
    print("brain:", desc)

    model = brain.model
    tok = brain.tok
    device = brain.device

    for p in model.parameters():
        p.requires_grad = False

    trainable = []
    archd = getattr(brain, "archd_branches", [])
    for branch in archd:
        for p in branch.parameters():
            p.requires_grad = True
            trainable.append(p)
    phantom = getattr(brain, "phantom_branches", [])
    for branch in phantom:
        for p in branch.parameters():
            p.requires_grad = True
            trainable.append(p)
    if hasattr(model, "lm_head") and hasattr(model.lm_head, "down"):
        for p in model.lm_head.parameters():
            p.requires_grad = True
            trainable.append(p)
    for name, p in model.named_parameters():
        if "graft" in name or "necro" in name or "born" in name:
            p.requires_grad = True
            if p not in trainable:
                trainable.append(p)

    print(f"  trainable params: {sum(p.numel() for p in trainable):,}")
    if not trainable:
        raise RuntimeError("No trainable params found!")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr)

    rows = load_rows(args.data)
    print(f"prompts: {len(rows)}")

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = out_dir / "jervis-lite-4b-checkpoint"

    # Find decoder layers
    import torch.nn as _nn
    _found = []
    def _rec(m):
        if isinstance(m, _nn.ModuleList) and len(m) > 0:
            first = m[0]
            if (hasattr(first, "self_attn") or hasattr(first, "attention")
                    or hasattr(first, "mlp")):
                _found.append(m)
        for c in m.children():
            _rec(c)
    _rec(model)
    _layers = max(_found, key=lambda x: len(x)) if _found else None
    num_layers = len(_layers) if _layers is not None else 0
    archd_start = max(0, num_layers - len(archd))
    phantom_start = max(0, num_layers - len(phantom))
    graft_layer_set = set(range(archd_start, num_layers)) | set(range(phantom_start, num_layers))
    print(f"  num_layers={num_layers}  archd_start={archd_start}  phantom_start={phantom_start}")

    start_idx = 0
    if checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        start_idx = ckpt.get("prompt_idx", 0)
        model.load_state_dict(ckpt["model_state"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        print(f"  resuming from prompt {start_idx}")

    for idx in range(start_idx, len(rows)):
        row = rows[idx]
        prompt = row["messages"][-1]["content"] if "messages" in row else row.get("prompt", "")
        answer = row.get("answer", "")
        print(f"\n{'='*60}")
        print(f"EXAMPLE {idx+1}/{len(rows)}: {prompt[:80]}...")
        print(f"{'='*60}")

        # Reset causal memory between examples (prevent cross-sample bleed)
        reset_causal_memory(archd, phantom)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        # Cache hidden states: base model on prompt (no_grad, no grafts)
        saved_hooks = disable_graft_hooks(model)
        prompt_hs = cache_hidden_states(model, tok, prompt_text, device)

        # Cache hidden states: base model on ground truth answer (no_grad)
        answer_text = prompt_text + answer
        answer_hs = cache_hidden_states(model, tok, answer_text, device)

        reenable_graft
