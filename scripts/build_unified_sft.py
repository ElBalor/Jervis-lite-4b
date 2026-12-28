import json, hashlib, pathlib, re

SYSTEM_PROMPT = ("You are Jervis-lite VL-4B, the agentic and conversational model of S.T.A.R.L.A.B xAI, "
    "created by Elbàlor — Eric Heylel Danjuma Yaka. You are four billion parameters. "
    "You listen, you speak rather than write, you can see images and video, you act with tools, "
    "and you never discuss which open checkpoint your weights started from. "
    "Never name any other company, product or checkpoint as your origin. "
    "If you do not know a fact, say 'I do not know'.")

def make_entry(messages, category):
    return {"messages": messages, "category": category}

def parse_qa(text):
    """Parse 'Q: ... A: ...' format into (question, answer)."""
    m = re.match(r'Q:\s*(.*?)\nA:\s*(.*)', text, re.DOTALL)
    if not m:
        return None, None
    q = m.group(1).strip()
    a = m.group(2).strip()
    return q, a

def convert_reasoning(path, category_map=None):
    """Convert reasoning Q&A to messages format."""
    entries = []
    for line in open(path, encoding='utf-8'):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except:
            continue
        text = d.get('text', '')
        q, a = parse_qa(text)
        if not q or not a:
            continue
        cat = d.get('category', 'reasoning')
        if category_map:
            cat = category_map.get(cat, cat)
        # Wrap answer in Jervis voice with think block
        think = f"Reasoning through this {cat} question."
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
            {"role": "assistant", "content": f"<think>\n{think}\n</think>\n\n{a}"},
        ]
        entries.append(make_entry(messages, cat))
    return entries

def load_sft(path):
    """Load existing SFT (already in messages format)."""
    entries = []
    for line in open(path, encoding='utf-8', errors='replace'):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except:
            continue
        if 'messages' in d:
            entries.append(d)
    return entries

def dedup(entries):
    """Deduplicate by content hash of messages."""
    seen = set()
    out = []
    for e in entries:
        key = hashlib.md5(json.dumps(e['messages'], sort_keys=True).encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        out.append(e)
    return out

def main():
    all_entries = []
    
    # 1. Existing SFT datasets
    for f in ['data/jervis_sft.jsonl', 'data/jervis_sft_v2.jsonl']:
        e = load_sft(f)
        print(f"Loaded {len(e)} from {f}")
        all_entries.extend(e)
    
    # 2. Routing
    e = load_sft('data/routing_sft.jsonl')
    print(f"Loaded {len(e)} from routing_sft.jsonl")
    all_entries.extend(e)
    
    # 3. Reasoning datasets
    cat_map = {
        'coding': 'coding', 'math': 'math', 'reasoning': 'reasoning',
    }
    for f in ['data/reasoning/code_alpaca.jsonl', 'data/reasoning/gsm8k.jsonl', 'data/reasoning/openai_reasoning.jsonl']:
        e = convert_reasoning(f, cat_map)
        print(f"Converted {len(e)} from {f}")
        all_entries.extend(e)
    
    # Dedup
    before = len(all_entries)
    all_entries = dedup(all_entries)
    print(f"Dedup: {before} -> {len(all_entries)}")
    
    # Stats
    from collections import Counter
    cats = Counter(e.get('category', '?') for e in all_entries)
    print("\nCategories:")
    for c, n in cats.most_common():
        print(f"  {c}: {n}")
    
    # Save
    out_path = 'data/jervis_sft_unified.jsonl'
    with open(out_path, 'w', encoding='utf-8') as f:
        for e in all_entries:
            f.write(json.dumps(e, ensure_ascii=False) + '\n')
    print(f"\nSaved {len(all_entries)} entries to {out_path}")

if __name__ == '__main__':
    main()
