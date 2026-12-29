"""Convert hudsongouge/microagent-sft-v1 to CMD format."""
import json, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DST = ROOT / "data" / "microagent_cmd.jsonl"

def main():
    from datasets import load_dataset
    ds = load_dataset("hudsongouge/microagent-sft-v1", split="train")
    print(f"Loaded {len(ds)} rows")

    rows = []
    skipped = 0
    idx = 0
    for ex in ds:
        messages = ex.get("messages", [])
        # Extract single-turn (user -> assistant) pairs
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

        # Already has <think> tags in content
        answer = asst_msg.strip()

        # Count sentences in clean answer
        clean = re.sub(r'<think>.*?</think>', '', answer, flags=re.DOTALL).strip()
        sents = [s.strip() for s in re.split(r'[.!?]+', clean) if s.strip()]
        n_sents = max(1, len(sents))

        domain = ex.get("domain", "agentic")

        rows.append({
            "id": f"microagent-{idx:05d}",
            "domain": domain,
            "messages": [{"role": "user", "content": user_msg}],
            "answer": answer,
            "checks": {
                "min_sentences": 1,
                "max_sentences": max(4, n_sents + 2),
            },
        })
        idx += 1

    with open(DST, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Converted {len(rows)} examples (skipped {skipped}) -> {DST}")

if __name__ == "__main__":
    main()
