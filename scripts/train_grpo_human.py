"""Human-scored GRPO with true policy gradients.

For each prompt:
  1. Generate N responses from the model (with system prompt)
  2. Auto-score each 0-1 (identity, repetition, length, content, coherence)
  3. Override scores by creating scores.json manually
  4. Compute advantages (reward - group_mean) / group_std
  5. Policy gradient update: loss = -advantage * log_prob
  6. Backprop through complex-valued params (Wirtinger autograd)
  7. Checkpoint every 10 prompts

Usage:
    python scripts/train_grpo_human.py --model /kaggle/input/datasets/hylelyaka/jervis-lite \\
        --data data/jervis_grpo_human.jsonl --group 4 --out /kaggle/working/jervis-run-v2
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import math
import re

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from jervis.persona import SYSTEM_PROMPT

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_rows(path):
    return [json.loads(ln) for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def group_advantages(rewards):
    r = torch.tensor(rewards, dtype=torch.float32)
    mean = r.mean()
    std = r.std() + 1e-8
    return ((r - mean) / std).tolist()


def auto_score(response, prompt_row):
    """Score a response 0-1 using heuristics + ground truth from dataset."""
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

    # 2. No repetition (0.2) - n-gram repetition detection
    words = text.split()
    has_repeat = any(words[i] == words[i+1] == words[i+2] for i in range(len(words)-2))
    # Also detect repeated 3-grams
    trigrams = [tuple(words[i:i+3]) for i in range(len(words)-2)]
    trigram_counts = {}
    for tg in trigrams:
        trigram_counts[tg] = trigram_counts.get(tg, 0) + 1
    has_trigram_repeat = any(c >= 3 for c in trigram_counts.values())
    # Also detect repeated 4+ word phrases
    has_phrase_repeat = False
    for n in range(4, min(8, len(words)//2)):
        phrases = [tuple(words[i:i+n]) for i in range(len(words)-n)]
        seen = set()
        for ph in phrases:
            if ph in seen:
                has_phrase_repeat = True
                break
            seen.add(ph)
    if not (has_repeat or has_trigram_repeat or has_phrase_repeat):
        score += 0.2
    else:
        score -= 0.2

    # 3. Length (0.15)
    sentences = [s.strip() for s in re.split(r'[.!?]+', response) if s.strip()]
    n_sent = len(sentences)
    if min_s <= n_sent <= max_s:
        score += 0.15
    elif n_sent < min_s:
        score -= 0.05
    else:
        score -= 0.1

    # 4. Content match with ground truth (0.25)
    if answer:
        key_words = set(w.lower() for w in re.findall(r'\b\w{4,}\b', answer))
        resp_words = set(w.lower() for w in re.findall(r'\b\w{4,}\b', response))
        if key_words:
            overlap = len(key_words & resp_words) / len(key_words)
            score += 0.25 * min(overlap * 2, 1.0)

    # 5. Coherence (0.1) - no gibberish
    if not re.search(r'[^\s]{20,}', response):
        score += 0.1

    # 6. EOS quality (0.1) - ends cleanly, no loops
    stripped = response.strip()
    if stripped and stripped[-1] in '.!?':
        score += 0.05
    if re.search(r'(.){5,}', response):
        score -= 0.1
    words = response.split()
    if len(words) > 20 and len(set(words)) < len(words) * 0.3:
        score -= 0.15
    # Detect repeated sentence patterns
    sents = [s.strip() for s in re.split(r'[.!?]+', response) if s.strip()]
    if len(sents) > 3:
        sent_set = set(sents)
        if len(sent_set) < len(sents) * 0.5:
            score -= 0.15

    return max(0.0, min(1.0, score))


def get_log_prob(model, tok, prompt_text, response_text, device):
    """Compute log probability of response given prompt."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt_text},
    ]
    prompt_text_fmt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = prompt_text_fmt + response_text
    proc = tok(text=full, return_tensors="pt").to(device)
    prompt_proc = tok(text=prompt_text_fmt, return_tensors="pt").to(device)
    ids = proc.input_ids
    prompt_len = prompt_proc.input_ids.shape[1]

    outputs = model(**proc)
    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]

    shift_logits = logits[:, prompt_len - 1:-1, :]
    shift_labels = ids[:, prompt_len:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
    return token_log_probs.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--data", default=str(ROOT / "data" / "jervis_grpo_human.jsonl"))
    ap.add_argument("--out", default="/kaggle/working/jervis-run-v2")
    ap.add_argument("--group", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--checkpoint-every", type=int, default=10)
    args = ap.parse_args()

    from jervis.brain import build_brain
    _lfo = True if args.model and pathlib.Path(args.model).is_dir() and (pathlib.Path(args.model) / "config.json").exists() else False
    brain, desc = build_brain("hf" if args.model else "auto", args.model or "Qwen/Qwen3-4B-Instruct-2507", local_files_only=_lfo)
    print("brain:", desc)

    model = brain.model
    tok = brain.tok
    device = brain.device

    # Gradient checkpointing: trade compute for memory (recompute activations
    # during backward instead of storing them). Needed for 4B on 16GB GPUs.
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        print("  gradient checkpointing enabled")

    # Load a separate CPU model for log_prob computation. The GPU model is
    # accelerate-dispatched; model.to("cpu") breaks device mapping.
    # CPU model uses system RAM (~200GB+) instead of GPU VRAM (14GB).
    from jervis.brain import build_brain as _bb
    cpu_brain, _ = _bb("hf", args.model or "Qwen/Qwen3-4B-Instruct-2507",
                       local_files_only=_lfo, no_device_map=True)
    cpu_model = cpu_brain.model
    cpu_model.eval()
    cpu_model.load_state_dict(model.state_dict(), strict=False)
    print("  CPU model loaded for log_prob computation")



    # Freeze base model
    for p in model.parameters():
        p.requires_grad = False

    # Collect trainable params
    trainable = []
    for p in model.parameters():
        if p.requires_grad:
            trainable.append(p)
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

    checkpoint_path = out_dir / "grpo_human_checkpoint.pt"
    scores_file = out_dir / "scores.json"
    resp_file = out_dir / "responses.json"

    # Resume from checkpoint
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

        # Load cached responses or generate new ones
        responses = None
        if resp_file.exists():
            try:
                cached = json.loads(resp_file.read_text())
                if str(idx) in cached:
                    responses = cached[str(idx)]["responses"]
                    print("  Using cached responses")
            except Exception:
                pass
        if responses is None:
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
            resp_file.parent.mkdir(parents=True, exist_ok=True)
            cached = {}
            if resp_file.exists():
                try:
                    cached = json.loads(resp_file.read_text())
                except Exception:
                    cached = {}
            cached[str(idx)] = {"prompt": prompt, "responses": responses}
            resp_file.write_text(json.dumps(cached, indent=2, ensure_ascii=False))

        # Auto-score (override by creating scores.json manually)
        scores = None
        if scores_file.exists():
            try:
                data = json.loads(scores_file.read_text())
                if str(idx) in data:
                    scores = data[str(idx)]
                    print(f"  Using manual scores from file: {scores}")
            except Exception:
                pass
        if scores is None:
            scores = [auto_score(r, row) for r in responses]
            print(f"  Auto-scores: {[round(s,2) for s in scores]}")
            # Save auto-scores for review
            existing_scores = {}
            if scores_file.exists():
                try:
                    existing_scores = json.loads(scores_file.read_text())
                except Exception:
                    existing_scores = {}
            existing_scores[str(idx)] = scores
            scores_file.write_text(json.dumps(existing_scores, indent=2))

        # Compute advantages
        advs = group_advantages(scores)
        print(f"  scores: {scores}  advs: {[round(a,3) for a in advs]}")

        # Policy gradient update
        model.train()
        for g in range(args.group):
            adv = advs[g]
            if abs(adv) < 1e-6:
                continue
            optimizer.zero_grad()
            # Sync weights to CPU model
            cpu_model.load_state_dict(model.state_dict(), strict=False)
            log_prob = get_log_prob(cpu_model, tok, prompt, responses[g], "cpu")
            loss = -adv * log_prob
            loss.backward()
            # Copy gradients from CPU to GPU params
            for (n1, p1), (n2, p2) in zip(model.named_parameters(), cpu_model.named_parameters()):
                if p1.requires_grad and p2.grad is not None:
                    p1.grad = p2.grad.to(p1.device)
            optimizer.step()
            print(f"  updated response {g+1}: adv={adv:.3f} loss={loss.item():.4f}")

        model.eval()

        # Checkpoint
        if (idx + 1) % args.checkpoint_every == 0:
            torch.save({
                "prompt_idx": idx + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            }, checkpoint_path)
            print(f"  CHECKPOINT saved at prompt {idx+1}")

    # Final save
    torch.save({
        "prompt_idx": len(rows),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }, checkpoint_path)
    print(f"\nDONE. {len(rows)} prompts scored. Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
PYEOF