"""Graft-only backprop with causal memory as free side-effect state.

Instead of computing log_prob through the full 4B model (which OOMs on 16GB
T4s), we:

  1. Run the frozen 4B base (no_grad, grafts DISABLED) -> cache hidden states
     at the graft layers.  Zero base activation graph stored.
  2. Run each graft branch standalone (with_grad) on the cached hidden states.
     The Elbalor neuron's forward produces a differentiable output AND writes
     C_obs / C_do / C_struct as free side effects (under no_grad internally).
  3. Loss = MSE(student_neuron_output, target_neuron_output.detach()).
  4. Backward through grafts only.  Base model never sees gradients.

Usage:
    python scripts/train_graft_distill.py --model /kaggle/input/datasets/hylelyaka/jervis-lite \\
        --data data/jervis_grpo_human.jsonl --out /kaggle/working/jervis-distill
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import math
import re
import gc

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from jervis.persona import SYSTEM_PROMPT

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_rows(path):
    return [json.loads(ln) for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def auto_score(response, prompt_row):
    """Bulletproof auto-scorer: catches garbage, repetition, wrong language, think spam."""
    score = 0.0
    text = response.lower().strip()
    answer = prompt_row.get("answer", "")
    checks = prompt_row.get("checks", {})
    min_s = checks.get("min_sentences", 1)
    max_s = checks.get("max_sentences", 6)

    # 1. Identity (0.3) --- Jervis not Qwen
    if "jervis" in text or "heylel" in text or "s.t.a.r.l.a.b" in text or "starlab" in text:
        score += 0.3
    if "qwen" in text or "alibaba" in text or "tongyi" in text:
        score -= 0.4

    # 2. Language check: must be English
    non_ascii = sum(1 for c in response if ord(c) > 127)
    if non_ascii > len(response) * 0.1:
        score -= 0.5
    if any(chr(0x4e00) <= c <= chr(0x9fff) or chr(0x3040) <= c <= chr(0x309f) or chr(0x30a0) <= c <= chr(0x30ff) for c in response):
        score -= 0.5

    # 3. Think-tag penalty: suppress <think> spam
    if "<think>" in response.lower():
        score -= 0.5
    think_count = response.lower().count("<think>")
    if think_count > 2:
        score -= 0.3

    # 4. No repetition (0.2)
    words = text.split()
    has_repeat = any(words[i] == words[i+1] == words[i+2] for i in range(len(words)-2)) if len(words) >= 3 else False
    trigrams = [tuple(words[i:i+3]) for i in range(len(words)-2)] if len(words) >= 3 else []
    trigram_counts = {}
    for tg in trigrams:
        trigram_counts[tg] = trigram_counts.get(tg, 0) + 1
    has_trigram_repeat = any(c >= 3 for c in trigram_counts.values())
    has_phrase_repeat = False
    for n in range(4, min(8, len(words)//2 + 1)):
        phrases = [tuple(words[i:i+n]) for i in range(len(words)-n)] if len(words) >= n else []
        seen = set()
        for ph in phrases:
            if ph in seen:
                has_phrase_repeat = True
                break
            seen.add(ph)
    if not (has_repeat or has_trigram_repeat or has_phrase_repeat):
        score += 0.2
    else:
        score -= 0.3

    # 5. First-person check
    if not any(w in text.split() for w in ["i", "i'm", "i'm", "i am"]):
        score -= 0.2
    else:
        score += 0.1

    # 6. Length (0.15)
    sentences = [s.strip() for s in __import__("re").split(r'[.!?]+', response) if s.strip()]
    n_sent = len(sentences)
    if min_s <= n_sent <= max_s:
        score += 0.15
    elif n_sent < min_s:
        score -= 0.05
    else:
        score -= 0.1

    # 7. Content match with ground truth (0.25)
    if answer:
        key_words = set(w.lower() for w in __import__("re").findall(r'\w{4,}', answer))
        resp_words = set(w.lower() for w in __import__("re").findall(r'\w{4,}', response))
        if key_words:
            overlap = len(key_words & resp_words) / len(key_words)
            score += 0.25 * min(overlap * 2, 1.0)

    # 8. Coherence (0.1) - no gibberish
    if not __import__("re").search(r'[^\s]{20,}', response):
        score += 0.1

    # 9. EOS quality (0.1)
    stripped = response.strip()
    if stripped and stripped[-1] in '.!?':
        score += 0.05
    if __import__("re").search(r'(.){5,}', response):
        score -= 0.1
    words = response.split()
    if len(words) > 20 and len(set(words)) < len(words) * 0.3:
        score -= 0.2
    sents = [s.strip() for s in __import__("re").split(r'[.!?]+', response) if s.strip()]
    if len(sents) > 3:
        sent_set = set(sents)
        if len(sent_set) < len(sents) * 0.5:
            score -= 0.2

    # 10. Minimum content check
    real_words = [w for w in words if len(w) >= 2 and w.isalpha()]
    if len(real_words) < 3:
        score -= 0.3

    return max(0.0, min(1.0, score))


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
    # Use forward hooks to capture hidden states (VL model skips them for text-only inputs)
    captured = {}
    hooks = []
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
    if _layers is not None:
        for i, layer in enumerate(_layers):
            def _hook(mod, inp, out, idx=i):
                # out may be tuple (hidden_states, ...) or just tensor
                h = out[0] if isinstance(out, tuple) else out
                captured[idx] = h.detach()
            hooks.append(layer.register_forward_hook(_hook))
    with torch.no_grad():
        outputs = model(**inputs)
    # Remove hooks
    for h in hooks:
        h.remove()
    # Build hidden_states tuple: [embedding, layer0, layer1, ..., layerN]
    # We only have decoder layer outputs, so prepend None for embedding
    # Actually, grafts are on top layers, so we just need those
    # Build a list aligned with layer indices
    num_l = len(_layers) if _layers is not None else 0
    hidden_states = [None] * (num_l + 1)  # index 0 = embedding (unused)
    for idx, h in captured.items():
        hidden_states[idx + 1] = h
    # Fill embedding slot with first available or zeros
    if hidden_states[1] is not None:
        hidden_states[0] = hidden_states[1]  # placeholder
    # Filter out None
    hidden_states = tuple(h if h is not None else hidden_states[1] for h in hidden_states)
    print(f"    [dbg2] input_keys={list(inputs.keys())} input_ids_shape={inputs['input_ids'].shape} captured_layers={len(captured)}")
    return hidden_states, inputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--data", default=str(ROOT / "data" / "jervis_grpo_human.jsonl"))
    ap.add_argument("--out", default="/kaggle/working/jervis-distill")
    ap.add_argument("--group", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--checkpoint-every", type=int, default=10)
    args = ap.parse_args()

    from jervis.brain import build_brain
    _model = args.model or "Qwen/Qwen3-VL-4B-Instruct"
    _p = pathlib.Path(_model)
    if _p.is_dir() and not (_p / "config.json").exists():
        print(f"ERROR: {_model} exists but has no config.json."
              f" Run SFT training first to create a merged model.", flush=True)
        sys.exit(1)
    if not _p.is_dir():
        print(f"Model path {_model} not found locally, will try HuggingFace hub.", flush=True)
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
    print(f"prompts: {len(rows)}  group: {args.group}")

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = out_dir / "distill_checkpoint.pt"
    resp_file = out_dir / "responses.json"

    # Determine layer counts
    # Find decoder layers (VL models nest them under language_model)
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
        print(f"\n{'='*60}")
        print(f"PROMPT {idx+1}/{len(rows)}: {prompt}")
        print(f"{'='*60}")

        # Generate responses
        responses = []
        for g in range(args.group):
            with torch.no_grad():
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ]
                text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = tok(text=text, return_tensors="pt").to(device)
                eos_id = getattr(tok, "eos_token_id", None) or getattr(getattr(tok, "tokenizer", None), "eos_token_id", None)
                output = model.generate(**inputs, max_new_tokens=200, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=eos_id, eos_token_id=eos_id)
                resp = tok.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
            responses.append(resp)
            print(f"\n  [{g+1}] {resp}\n")

        # Score responses
        scores = [auto_score(r, row) for r in responses]
        print(f"  scores: {[round(s,2) for s in scores]}")

        # Pick best response as target (tie-break by length + repetition)
        def tiebreak_key(i):
            r = responses[i]
            words = r.split()
            # Prefer shorter responses with fewer repeats
            repeat_pen = len(words) - len(set(words))
            return (scores[i], -repeat_pen, -len(words))
        best_idx = max(range(len(scores)), key=tiebreak_key)
        target_text = responses[best_idx]
        print(f"  target: response {best_idx+1} (score={scores[best_idx]:.2f})")

        # Reset causal memory between prompts (prevent cross-sample bleed)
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

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        # Cache hidden states (base model, no_grad, no grafts)
        saved_hooks = disable_graft_hooks(model)
        target_full = prompt_text + target_text
        target_hs, _ = cache_hidden_states(model, tok, target_full, device)
        # target_hs is tuple of (num_layers+1) tensors

        for g in range(args.group):
            if g == best_idx:
                continue
            adv = scores[g] - scores[best_idx]
            if abs(adv) < 1e-6:
                continue

            student_full = prompt_text + responses[g]
            student_hs, _ = cache_hidden_states(model, tok, student_full, device)
            print(f"  [dbg] student_hs={len(student_hs)} target_hs={len(target_hs)} num_layers={num_layers} device={device}")

            optimizer.zero_grad()
            total_loss = None

            n_hs = len(student_hs)
            for layer_idx in range(num_layers):
                if layer_idx not in graft_layer_set:
                    continue
                if layer_idx + 1 >= n_hs:
                    continue
                # hidden_states[layer_idx+1] = output of layer layer_idx
                sh = student_hs[layer_idx + 1]
                th = target_hs[layer_idx + 1]

                # ArchD
                ai = layer_idx - archd_start
                if 0 <= ai < len(archd):
                    branch = archd[ai]
                    _dev = next(branch.parameters()).device
                    sh_d = sh.to(_dev)
                    th_d = th.to(_dev)
                    with torch.set_grad_enabled(True):
                        student_out = branch(sh_d)
                    with torch.no_grad():
                        target_out = branch(th_d).detach()
                    student_out = student_out.to(sh.device)
                    target_out = target_out.to(th.device)
                    # Handle different sequence lengths (truncate to min)
                    min_seq = min(student_out.shape[1], target_out.shape[1])
                    student_out = student_out[:, :min_seq, :]
                    target_out = target_out[:, :min_seq, :]
                    loss = F.mse_loss(student_out.float(), target_out.float())
                    if total_loss is None:
                        total_loss = loss
                    else:
                        total_loss = total_loss + loss

                # Phantom
                pi = layer_idx - phantom_start
                if 0 <= pi < len(phantom):
                    branch = phantom[pi]
                    _dev = next(branch.parameters()).device
                    sh_d = sh.to(_dev)
                    th_d = th.to(_dev)
                    with torch.set_grad_enabled(True):
                        student_out = branch(sh_d)
                    with torch.no_grad():
                        target_out = branch(th_d).detach()
                    student_out = student_out.to(sh.device)
                    target_out = target_out.to(th.device)
                    min_seq = min(student_out.shape[1], target_out.shape[1])
                    student_out = student_out[:, :min_seq, :]
                    target_out = target_out[:, :min_seq, :]
                    loss = F.mse_loss(student_out.float(), target_out.float())
                    if total_loss is None:
                        total_loss = loss
                    else:
                        total_loss = total_loss + loss

            if total_loss is not None and total_loss.requires_grad:
                total_loss.backward()
                optimizer.step()
                print(f"  updated response {g+1}: loss={total_loss.item():.4f}")

        # Re-enable graft hooks
        reenable_graft_hooks(saved_hooks)

        model.eval()

        if (idx + 1) % args.checkpoint_every == 0:
            torch.save({
                "prompt_idx": idx + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            }, checkpoint_path)
            print(f"  CHECKPOINT saved at prompt {idx+1}")

    torch.save({
        "prompt_idx": len(rows),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }, checkpoint_path)
    print(f"\nDONE. {len(rows)} prompts processed. Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
PYEOF
