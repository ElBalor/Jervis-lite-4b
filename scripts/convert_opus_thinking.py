"""Convert Farseen0/opus-4.6-reasoning-sft-12k to CMD training format."""
import json, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DST = ROOT / "data" / "opus_thinking_cmd.jsonl"

def main():
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: 'datasets' not installed. pip install datasets")
        sys.exit(1)

    print("Loading Farseen0/opus-4.6-reasoning-sft-12k from HuggingFace...")
    ds = load_dataset("Farseen0/opus-4.6-reasoning-sft-12k", split="train")
    print(f"Loaded {len(ds)} examples")

    rows = []
    skipped = 0
    for i, ex in enumerate(ds):
        messages = ex.get("messages", [])
        # Find user and assistant messages
        user_msg = None
        asst_msg = None
        for m in messages:
            if m.get("role") == "user":
                user_msg = m.get("content", "")
            elif m.get("role") == "assistant":
                asst_msg = m.get("content", "")

        if not user_msg or not asst_msg:
            skipped += 1
            continue

        # Strip <think> tags for answer (keep thinking in answer for training)
        # CMD uses the full assistant response as target
        answer = asst_msg.strip()

        # Count sentences (excluding <think> blocks)
        clean = re.sub(r'<think>.*?</think>', '', answer, flags=re.DOTALL).strip()
        sents = [s.strip() for s in re.split(r'[.!?]+', clean) if s.strip()]
        n_sents = max(1, len(sents))

        row = {
            "id": f"opus-thinking-{i:05d}",
            "domain": "reasoning",
            "messages": [{"role": "user", "content": user_msg}],
            "answer": answer,
            "checks": {
                "min_sentences": 1,
                "max_sentences": max(4, n_sents + 2),
            },
        }
        rows.append(row)

    with open(DST, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Converted {len(rows)} examples (skipped {skipped}) -> {DST}")

if __name__ == "__main__":
    main()
