"""Convert ENERZAiKR/agentic-think-v1 to single-turn CMD format.

Extracts each (user, assistant) pair from multi-turn conversations.
Each assistant turn's reasoning_content is wrapped in <think> tags.
"""
import json, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DST = ROOT / "data" / "agentic_think_cmd.jsonl"

def main():
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: 'datasets' not installed. pip install datasets")
        sys.exit(1)

    print("Loading ENERZAiKR/agentic-think-v1 from HuggingFace...")
    ds = load_dataset("ENERZAiKR/agentic-think-v1", split="train")
    print(f"Loaded {len(ds)} conversations")

    rows = []
    skipped = 0
    idx = 0
    for ex in ds:
        messages = ex.get("messages", [])
        # Walk through conversation, extract (user, assistant) pairs
        for i, m in enumerate(messages):
            if m.get("role") != "assistant":
                continue
            # Find the preceding user message
            user_msg = None
            for j in range(i - 1, -1, -1):
                if messages[j].get("role") == "user":
                    user_msg = messages[j].get("content", "")
                    break
            if not user_msg:
                skipped += 1
                continue

            # Build answer: <think> reasoning </think> + content
            reasoning = m.get("reasoning_content", "")
            content = m.get("content", "")
            if reasoning:
                answer = f"<think>\n{reasoning.strip()}\n</think>\n\n{content.strip()}"
            else:
                answer = content.strip()

            if not answer:
                skipped += 1
                continue

            # Count sentences in clean answer
            clean = re.sub(r'<think>.*?</think>', '', answer, flags=re.DOTALL).strip()
            sents = [s.strip() for s in re.split(r'[.!?]+', clean) if s.strip()]
            n_sents = max(1, len(sents))

            rows.append({
                "id": f"agentic-think-{idx:06d}",
                "domain": "agentic",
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

    print(f"Extracted {len(rows)} single-turn examples (skipped {skipped}) -> {DST}")

if __name__ == "__main__":
    main()
