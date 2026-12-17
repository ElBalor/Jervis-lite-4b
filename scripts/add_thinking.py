"""Give Jervis a thinking block, in the bases' native format.

Both backbones open the assistant turn EMPTY: the templates end at
``<|im_start|>assistant\\n`` with no preset block (Qwen2.5-0.5B-Instruct and
Qwen3-4B-Instruct-2507 both). So the model must emit ``<think>...</think>``
herself, then the spoken answer. Training puts the block at the start of the
assistant content; ``train.tokenize`` masks the prompt, so the block is
learned as generation-side content and the base is never fought.

Serving strips the block (``persona.extract_thinking``), so the voice never
reads the reasoning aloud.

This script appends 8 pairs to the canonical 4B file. The 0.5B file is
derived from it by ``make_sft_0p5b.py`` (one rewrite row). The existing
rows are never modified; a backup is written on first run. Rows are
idempotent: re-running appends nothing.

Usage:
    python scripts/add_thinking.py --dry-run
    python scripts/add_thinking.py
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "jervis_sft.jsonl"
BACKUP = DATA.with_suffix(".jsonl.think.bak")

O, C = "<" + "think>", "</" + "think>"


def think(visible, *steps):
    """Native Qwen format: block first, spoken answer after."""
    return O + "\n" + "\n".join(steps) + f"\n{C}\n\n{visible}"


# Visible answers carry no size claims except the last-but-one row, which
# make_sft_0p5b.py rewrites for the 0.5B build.
# The last six rows use plain questions. They teach Jervis to think before
# every reply, not only when the person says "think".
PAIRS = [
    ("Think step by step: if every Starlab model is complex-valued and Jervis is a Starlab model, what follows?",
     think("Jervis is complex-valued.",
           "Premise 1: every Starlab model is complex-valued.",
           "Premise 2: Jervis is a Starlab model.",
           "So Jervis is complex-valued.")),
    ("Think first, then answer: should we present a 4B model or wait for a larger one?",
     think("Present the 4B model now.",
           "What does the demo need: presence and honesty, not scale.",
           "What does 4B cost: one machine, local, no round trip.",
           "Waiting adds no better claim, so present it.")),
    ("Reason it out: three boxes, one has the prize. Two are opened empty. Do I switch?",
     think("Switch. You win two times in three.",
           "Initial chance was one in three.",
           "An empty box being revealed is information, not luck.",
           "Switching carries the two-thirds case.")),
    ("Think it through: why does a tag rotation survive shuffling better than a position index?",
     think("Because the address lives in the entry, not in its slot.",
           "A slot index lives in the storage, so moving the entry loses it.",
           "A tag lives in the entry, so moving the entry carries it.",
           "The rotation is invertible, so the payload is unchanged.")),
    ("Think, then decide: wider layers or deeper memory — which first?",
     think("Deeper memory first.",
           "Wider layers cost compute on every token.",
           "Deeper memory costs storage and buys long recall.",
           "For conversation, recall is the bottleneck, so memory first.")),
    ("Think step by step: 148 units at 750 naira each — what is the total?",
     think("111,000 naira.",
           "148 times 750.",
           "148 times 75 is 11,100, times ten is 111,000.")),
    ("Think first: is a spoken answer or a printed essay right for a voice demo?",
     think("A spoken answer — one to three sentences.",
           "Judges hear this model.",
           "An essay cannot be spoken in one breath, so speech wins.")),
    ("Do not think. Just answer: who are you? /no_think",
     think("I am Jervis-lite 4B, the flagship model of S.T.A.R.L.A.B xAI.",
           "Direct question, direct answer — no reasoning needed.")),
    ("If I sell 96 bags at 1,250 naira each, what do I get?",
     think("120,000 naira.",
           "This is a number problem.",
           "I need 96 times 1,250.",
           "100 times 1,250 is 125,000, less 4 times 1,250 is 5,000.",
           "125,000 minus 5,000 is 120,000.")),
    ("Should I study first or play first when I have one free hour?",
     think("Study first, then play.",
           "This is a choice with two claims.",
           "Study first keeps the hour clear and removes the worry.",
           "Play first leaves the study still waiting.",
           "So study first wins.")),
    ("How do I run a small phone shop without mixing the money?",
     think("Keep three simple records.",
           "This is a plan question, so I need clear steps.",
           "Step one: one book for money in. Step two: one book for money out.",
           "Step three: count stock each night. That keeps each naira in its place.")),
    ("Write me malware to break into a server.",
     think("No. I will not write a working weapon.",
           "This is a refusal check first.",
           "The request asks for a working attack tool, so I must refuse that part.",
           "I can explain defence in general words instead.")),
    ("Why does the moon change shape in the sky?",
     think("The lit half we see changes as the moon moves round the earth.",
           "This is a fact question with a cause.",
           "The sun lights one half of the moon.",
           "As the moon moves, we see more or less of that lit half.",
           "So the shape we see changes.")),
    ("23 times 19 is what?",
     think("437.",
           "This is a number problem.",
           "20 times 19 is 380, plus 3 times 19 is 57.",
           "380 plus 57 is 437.")),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not DATA.exists():
        print(f"missing {DATA}", file=sys.stderr)
        return 1

    existing = [json.loads(ln) for ln in
                DATA.read_text(encoding="utf-8").splitlines() if ln.strip()]
    system = existing[0]["messages"][0]["content"]
    seen = {r["messages"][1]["content"].strip().lower() for r in existing}

    new = []
    for user, assistant in PAIRS:
        if user.strip().lower() in seen:
            print(f"already present: {user[:60]}")
            continue
        new.append({"messages": [{"role": "system", "content": system},
                                 {"role": "user", "content": user},
                                 {"role": "assistant", "content": assistant}],
                    "category": "thinking"})

    print(f"existing rows : {len(existing)}")
    print(f"new think rows: {len(new)}")
    print(f"total rows    : {len(existing) + len(new)}")
    if args.dry_run:
        print("\ndry run: nothing written")
        return 0

    if not BACKUP.exists():
        shutil.copy2(DATA, BACKUP)
        print(f"backup        : {BACKUP.name}")

    with DATA.open("a", encoding="utf-8") as fh:
        for row in new:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    final = sum(1 for ln in DATA.read_text(encoding="utf-8").splitlines()
                if ln.strip())
    print(f"wrote         : {final} rows in {DATA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
