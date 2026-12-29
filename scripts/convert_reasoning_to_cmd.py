"""Convert Q/A reasoning data to CMD training format."""
import json, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "reasoning"
DST = ROOT / "data" / "reasoning_cmd.jsonl"

SYSTEM_PROMPT = "You are Jervis-lite 4B. Answer the question directly."

def parse_qa(text):
    """Extract Q and A from 'Q: ...\nA: ...' format."""
    q_match = re.search(r'Q:\s*(.*?)(?=\nA:|$)', text, re.DOTALL)
    a_match = re.search(r'A:\s*(.*)', text, re.DOTALL)
    q = q_match.group(1).strip() if q_match else ""
    a = a_match.group(1).strip() if a_match else ""
    return q, a

def main():
    rows = []
    idx = 0
    for f in sorted(SRC.glob("*.jsonl")):
        domain = f.stem  # code_alpaca, gsm8k, openai_reasoning
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                text = d.get("text", "")
                q, a = parse_qa(text)
                if not q or not a:
                    continue
                # Count sentences in answer
                sents = [s.strip() for s in re.split(r'[.!?]+', a) if s.strip()]
                n_sents = max(1, len(sents))
                row = {
                    "id": f"{domain}-{idx:04d}",
                    "domain": d.get("category", domain),
                    "messages": [{"role": "user", "content": q}],
                    "answer": a,
                    "checks": {
                        "min_sentences": 1,
                        "max_sentences": max(4, n_sents + 2),
                    },
                }
                rows.append(row)
                idx += 1

    with open(DST, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Converted {len(rows)} examples -> {DST}")

if __name__ == "__main__":
    main()
