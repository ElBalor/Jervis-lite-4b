"""SFT-CMD: graft-only distillation with ground truth as target.

No generation. No scoring. No groups. Ground truth as target.
After training: saves full deployable folder (base + grafts as separate files).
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
    inputs = tok(text=text, return_tensors="pt", truncation=True, max_length=512).to(device)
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
    ap.add_argument("--lr", type=float, default=5e-7)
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

    print("  trainable params:", sum(p.numel() for p in trainable))
    if not trainable:
        raise RuntimeError("No trainable params found!")

    rows = load_rows(args.data)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)

    import math
    warmup_steps = 1000
    total_steps = len(rows)
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(f"examples: {len(rows)}")

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = out_dir / "jervis-lite-4b-checkpoint"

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
        print(f"  resuming from example {start_idx}")

    for idx in range(start_idx, len(rows)):
        row = rows[idx]
        prompt = row["messages"][-1]["content"] if "messages" in row else row.get("prompt", "")
        answer = row.get("answer", "")
        if idx % 100 == 0:
            print(f"EXAMPLE {idx+1}/{len(rows)}  lr={scheduler.get_last_lr()[0]:.2e}")

        reset_causal_memory(archd, phantom)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        saved_hooks = disable_graft_hooks(model)
        prompt_hs = cache_hidden_states(model, tok, prompt_text, device)

        answer_text = prompt_text + answer
        answer_hs = cache_hidden_states(model, tok, answer_text, device)

        reenable_graft_hooks(saved_hooks)

        optimizer.zero_grad()
        total_loss = None
        n_hs = len(prompt_hs)

        for layer_idx in range(num_layers):
            if layer_idx not in graft_layer_set:
                continue
            if layer_idx + 1 >= n_hs:
                continue
            ph = prompt_hs[layer_idx + 1]
            ah = answer_hs[layer_idx + 1]

            ai = layer_idx - archd_start
            if 0 <= ai < len(archd):
                branch = archd[ai]
                _dev = next(branch.parameters()).device
                ph_d = ph.to(_dev)
                ah_d = ah.to(_dev)
                with torch.set_grad_enabled(True):
                    student_out = branch(ph_d)
                with torch.no_grad():
                    target_out = branch(ah_d).detach()
                student_out = student_out.to(ph.device)
                target_out = target_out.to(ah.device)
                min_seq = min(student_out.shape[1], target_out.shape[1])
                student_out = student_out[:, :min_seq, :]
                target_out = target_out[:, :min_seq, :]
                loss = F.mse_loss(student_out.float(), target_out.float(), reduction="mean")
                if total_loss is None:
                    total_loss = loss
                else:
                    total_loss = total_loss + loss

            pi = layer_idx - phantom_start
            if 0 <= pi < len(phantom):
                branch = phantom[pi]
                _dev = next(branch.parameters()).device
                ph_d = ph.to(_dev)
                ah_d = ah.to(_dev)
                with torch.set_grad_enabled(True):
                    student_out = branch(ph_d)
                with torch.no_grad():
                    target_out = branch(ah_d).detach()
                student_out = student_out.to(ph.device)
                target_out = target_out.to(ah.device)
                min_seq = min(student_out.shape[1], target_out.shape[1])
                student_out = student_out[:, :min_seq, :]
                target_out = target_out[:, :min_seq, :]
                loss = F.mse_loss(student_out.float(), target_out.float(), reduction="mean")
                if total_loss is None:
                    total_loss = loss
                else:
                    total_loss = total_loss + loss

        if total_loss is not None and total_loss.requires_grad:
            # Normalize by number of contributing layers to prevent scale amplification
            n_contrib = max(1, sum(1 for li in range(num_layers) if li in graft_layer_set and li + 1 < n_hs))
            total_loss = total_loss / n_contrib
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=0.1)
            optimizer.step()
            scheduler.step()
            if idx % 10 == 0:
                print(f"  ex {idx+1}: loss={total_loss.item():.4f}")
        else:
            if idx % 100 == 0:
                print("  (no loss computed)")

        model.eval()

        if (idx + 1) % args.checkpoint_every == 0:
            torch.save({
                "prompt_idx": idx + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            }, checkpoint_path)
            print(f"  CHECKPOINT saved at example {idx+1}")

    # MERGE: save full deployable folder (base + grafts as separate files)
    print("[MERGE] Saving full deployable model folder...")
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    print(f"  base model + tokenizer saved to {out_dir}")

    # Save dataset alongside model
    import shutil
    data_src = pathlib.Path(args.data)
    if data_src.exists():
        shutil.copy2(data_src, out_dir / data_src.name)
        print(f"  dataset copied -> {out_dir / data_src.name}")
    else:
        print(f"  WARNING: dataset not found at {data_src}")

    if archd:
        try:
            from jervis.phantom_graft import save_archd_branch
            path = save_archd_branch(archd, out_dir)
            print(f"  archd branch -> {path}")
        except Exception as e:
            print(f"  archd save failed: {e}")
            torch.save({"state": [b.state_dict() for b in archd]}, out_dir / "archd_branch.pt")
            print("  archd branch (fallback) -> " + str(out_dir / "archd_branch.pt"))

    if phantom:
        try:
            from jervis.phantom_graft import save_phantom_gate
            path = save_phantom_gate(phantom, out_dir)
            print(f"  phantom gate -> {path}")
        except Exception as e:
            print(f"  phantom save failed: {e}")
            torch.save({"state": [b.state_dict() for b in phantom]}, out_dir / "phantom_gate.pt")
            print("  phantom gate (fallback) -> " + str(out_dir / "phantom_gate.pt"))

    torch.save({
        "prompt_idx": len(rows),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }, checkpoint_path)
    print(chr(10) + "DONE. " + str(len(rows)) + " examples processed.")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Deployable folder: {out_dir}")
    print("Anyone can load with: build_brain(hf, out_dir)")


if __name__ == "__main__":
    main()
