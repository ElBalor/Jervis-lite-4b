"""GRPO-style group sampling with the rule reward (no TRL dependency).

Reads prompts from data/jervis_grpo.jsonl. For each prompt it samples a
group of agent runs from the model, scores each with jervis.reward.score_grpo
(decision, args, answer, honesty, style), computes group-relative advantages
and keeps the positive-advantage winners as SFT rows for the policy step.

Writes winners incrementally (flush after each prompt) and supports --resume
to skip already-processed prompts after a Kaggle disconnect.

Usage:
    python scripts/train_grpo_think.py --dry-run
    python scripts/train_grpo_think.py --model runs/jervis-4b/merged-quant \
        --data data/jervis_grpo.jsonl --limit 30 --group 4 \
        --out runs/grpo_winners.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from jervis.agent import JervisAgent
from jervis.reward import group_advantages, score_grpo

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "jervis_grpo.jsonl"


def load_rows(path, limit=0):
    rows = [json.loads(ln) for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows[:limit] if limit else rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--out", default="runs/grpo_winners.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="resume from existing out file, skip already-processed prompts")
    args = ap.parse_args()

    # Auto-detect model path if it doesn't exist locally
    if args.model and not (pathlib.Path(args.model).is_dir()
                           and (pathlib.Path(args.model) / "config.json").exists()):
        for fallback in ["/kaggle/input/datasets/hylelyaka/jervis-lite",
                         "/kaggle/working/jervis-run/merged"]:
            fp = pathlib.Path(fallback)
            if fp.is_dir() and (fp / "config.json").exists():
                args.model = fallback
                break

    if args.dry_run:
        demo_out = {"reply": "437.", "mode": "tool",
                    "trace": [{"step": "tool", "tool": "calc", "args": {"expr": "23*19"}, "ok": True, "result": 437}]}
        demo = score_grpo({"expect": "action", "accept": ["action:tool:calc"], "arg_keys": ["expr"],
                           "answer_contains": ["437"]}, demo_out, "This needs calc.")
        print("dry-run reward:", demo)
        print("dry-run advantages:", group_advantages([1.0, 0.4, 0.0, 0.2]))
        print("rows in data file:", len(load_rows(args.data)))
        print("no model loaded, no training claimed")
        return 0

    from jervis.brain import build_brain
    _lfo = True if args.model and pathlib.Path(args.model).is_dir()             and (pathlib.Path(args.model) / "config.json").exists() else False
    brain, desc = build_brain("hf" if args.model else "auto",
                              args.model or "Qwen/Qwen3-4B-Instruct-2507",
                              local_files_only=_lfo)
    print("brain:", desc)
    agent = JervisAgent(brain)
    rows = load_rows(args.data, args.limit)
    print(f"prompts: {len(rows)}  group: {args.group}")

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume: load already-processed prompt ids
    done_ids = set()
    winners = []
    totals = []
    if args.resume and out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                w = json.loads(ln)
                winners.append(w)
                done_ids.add(w.get("id"))
        print(f"  resuming: {len(done_ids)} prompts already done, "
              f"{len(winners)} winners loaded", flush=True)

    # Open in append mode for incremental writes
    fh = out_path.open("a", encoding="utf-8")
    try:
        for i, row in enumerate(rows, 1):
            if row["id"] in done_ids:
                print(f"  {i}/{len(rows)} skip (already done)", flush=True)
                continue
            msgs = row["messages"]
            user = msgs[-1]["content"]
            history = msgs[:-1]
            group = []
            for _ in range(args.group):
                out = agent.run(user, history=history)
                sc = score_grpo(row["checks"], out, agent.last_thinking)
                group.append((sc, out))
            _scores = [g[0]["total"] for g in group]
            adv = group_advantages(_scores)
            totals.append(max(_scores))
            print(f"  prompt {i}: scores={[round(s,3) for s in _scores]} "
                  f"best={max(_scores):.3f} adv={[round(a,3) for a in adv]}", flush=True)
            for (sc, out), a in zip(group, adv):
                if a > 0:
                    _reply = out.get("reply", "")
                    _words = _reply.split()
                    _has_rep = any(_words[i] == _words[i+1] == _words[i+2]
                                   for i in range(len(_words) - 2))
                    if _has_rep:
                        print(f"    SKIP (repetitive): {_reply[:80]}", flush=True)
                        continue  # hard filter: skip repetitive winners
                    w = {
                        "messages": msgs + [{"role": "assistant", "content": out.get("reply", "")}],
                        "id": row["id"], "block": row["block"],
                        "reward": sc["total"], "parts": sc["parts"], "advantage": a,
                        "mode": out.get("mode"), "trace": out.get("trace") or [],
                    }
                    winners.append(w)
                    fh.write(json.dumps(w, ensure_ascii=False) + "\n")
                    fh.flush()
            if i % 10 == 0 or i == len(rows):
                print(f"  {i}/{len(rows)} done, mean best reward so far "
                      f"{sum(totals)/len(totals):.3f}", flush=True)
    finally:
        fh.close()

    print(f"wrote {len(winners)} positive-advantage rows -> {out_path}")
    print("next: fine-tune on winners with jervis.train (SFT export), then merge + quantize")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
