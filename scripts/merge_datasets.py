"""Merge reasoning_cmd + opus_thinking_cmd + routing_sft into one CMD dataset."""
import json, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DST = ROOT / "data" / "jervis_cmd_merged.jsonl"

def convert_routing(path):
    """Convert routing_sft.jsonl (tool-call format) to CMD format."""
    rows = []
    idx = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            messages = d.get("messages", [])
            user_msg = None
            asst_msg = None
            for m in messages:
                if m.get("role") == "user":
                    user_msg = m.get("content", "")
                elif m.get("role") == "assistant":
                    asst_msg = m.get("content", "")
            if not user_msg or not asst_msg:
                continue
            sents = [s.strip() for s in re.split(r'[.!?]+', asst_msg) if s.strip()]
            n_sents = max(1, len(sents))
            rows.append({
                "id": f"routing-{idx:04d}",
                "domain": "routing",
                "messages": [{"role": "user", "content": user_msg}],
                "answer": asst_msg,
                "checks": {"min_sentences": 1, "max_sentences": max(4, n_sents + 2)},
            })
            idx += 1
    return rows

def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

def main():
    all_rows = []

    # 1. reasoning_cmd.jsonl
    p = ROOT / "data" / "reasoning_cmd.jsonl"
    if p.exists():
        r = load_jsonl(p)
        all_rows.extend(r)
        print(f"  reasoning_cmd: {len(r)}")

    # 2. opus_thinking_cmd.jsonl
    p = ROOT / "data" / "opus_thinking_cmd.jsonl"
    if p.exists():
        r = load_jsonl(p)
        all_rows.extend(r)
        print(f"  opus_thinking_cmd: {len(r)}")

    # 3. routing_sft.jsonl (converted)
    p = ROOT / "data" / "routing_sft.jsonl"
    if p.exists():
        r = convert_routing(p)
        all_rows.extend(r)
        print(f"  routing_sft (converted): {len(r)}")

    # 4. microagent_cmd.jsonl
    p = ROOT / "data" / "microagent_cmd.jsonl"
    if p.exists():
        r = load_jsonl(p)
        all_rows.extend(r)
        print(f"  microagent_cmd: {len(r)}")

    # Re-index IDs
    for i, row in enumerate(all_rows):
        row["id"] = f"merged-{i:05d}"

    with open(DST, "w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nTotal merged: {len(all_rows)} -> {DST}")

    # Domain breakdown
    from collections import Counter
    domains = Counter(r["domain"] for r in all_rows)
    print("Domains:", dict(domains))

if __name__ == "__main__":
    main()
