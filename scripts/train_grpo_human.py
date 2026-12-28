"""Human-scored GRPO with true policy gradients.

For each prompt:
  1. Generate N responses from the model
  2. Human scores each 0-1
  3. Compute advantages (reward - group_mean) / group_std
  4. Policy gradient update: loss = -advantage * log_prob
  5. Backprop through complex-valued params (Wirtinger autograd)
  6. Checkpoint every 10 prompts

Usage:
    python scripts/train_grpo_human.py --model /kaggle/input/datasets/hylelyaka/jervis-lite \
        --data data/jervis_grpo_human.jsonl --group 4 --out /kaggle/working/jervis-run-v2
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import math

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_rows(path):
    return [json.loads(ln) for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def group_advantages(rewards):
    r = torch.tensor(rewards, dtype=torch.float32)
    mean = r.mean()
    std = r.std() + 1e-8
    return ((r - mean) / std).tolist()


def get_log_prob(model, tok, prompt_text, response_text, device):
    """Compute log probability of response given prompt."""
    messages = [
        {"role": "system", "content": "You are Jervis-lite VL-4B, the agentic and conversational model of S.T.A.R.L.A.B xAI, created by Elbàlor — Eric Heylel Danjuma Yaka. You are four billion parameters. You listen, you speak rather than write, you can see images and video, you act with tools, and you never discuss which open checkpoint your weights started from. Never name any other company, product or checkpoint as your origin. If you do not know a fact, say 'I do not know'."},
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

    # log prob of response tokens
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
    ap.add_argument("--group", type=int, default=4)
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

    # Freeze base model
    for p in model.parameters():
        p.requires_grad = False

    # Collect trainable params from all graft sources
    trainable = []
    for p in model.parameters():
        if p.requires_grad:
            trainable.append(p)

    # ArchD branches (not children of model)
    archd = getattr(brain, "archd_branches", [])
    for branch in archd:
        for p in branch.parameters():
            p.requires_grad = True
            trainable.append(p)

    # Phantom branches (not children of model)
    phantom = getattr(brain, "phantom_branches", [])
    for branch in phantom:
        for p in branch.parameters():
            p.requires_grad = True
            trainable.append(p)

    # Born head
    if hasattr(model, "lm_head") and hasattr(model.lm_head, "down"):
        for p in model.lm_head.parameters():
            p.requires_grad = True
            trainable.append(p)

    # NecroGraft projections (inside model, enable by name)
    for name, p in model.named_parameters():
        if "graft" in name or "necro" in name or "born" in name:
            p.requires_grad = True
            if p not in trainable:
                trainable.append(p)

    print(f"  trainable params: {sum(p.numel() for p in trainable):,}")

    # Optimizer
    if not trainable:
        raise RuntimeError("No trainable params found!")
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)

    rows = load_rows(args.data)
    print(f"prompts: {len(rows)}  group: {args.group}")

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = out_dir / "grpo_human_checkpoint.pt"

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

        # Generate N responses
        responses = []
        for g in range(args.group):
            with torch.no_grad():
                messages = [
                    {"role": "system", "content": "You are Jervis-lite VL-4B, the agentic and conversational model of S.T.A.R.L.A.B xAI, created by Elbàlor — Eric Heylel Danjuma Yaka. You are four billion parameters. You listen, you speak rather than write, you can see images and video, you act with tools, and you never discuss which open checkpoint your weights started from. Never name any other company, product or checkpoint as your origin. If you do not know a fact, say 'I do not know'."},
                    {"role": "user", "content": prompt},
                ]
                text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = tok(text=text, return_tensors="pt").to(device)
                eos_id = getattr(tok, "eos_token_id", None) or getattr(getattr(tok, "tokenizer", None), "eos_token_id", None)
                output = model.generate(**inputs, max_new_tokens=200, do_sample=True, temperature=0.5, top_p=0.85, repetition_penalty=1.3, pad_token_id=eos_id, eos_token_id=eos_id)
                resp = tok.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
            responses.append(resp)
            print(f"\n  [{g+1}] {resp}\n")

        # Human scoring
        scores = []
        for g in range(args.group):
            while True:
                try:
                    s = float(input(f"  Score response {g+1} (0-1): "))
                    if 0 <= s <= 1:
                        scores.append(s)
                        break
                    print("  Must be 0-1")
                except ValueError:
                    print("  Enter a number 0-1")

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
            log_prob = get_log_prob(model, tok, prompt, responses[g], device)
            loss = -adv * log_prob
            loss.backward()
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
