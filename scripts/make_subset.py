import json, random, os
from collections import defaultdict, Counter

random.seed(42)
TARGET = 3300
MIN_PER_DOMAIN = 5

# Load all examples grouped by domain
by_domain = defaultdict(list)
with open('data/jervis_cmd_merged.jsonl', encoding='utf-8') as f:
    for line in f:
        obj = json.loads(line)
        by_domain[obj.get('domain', 'unknown')].append(obj)

# Proportional allocation
total = sum(len(v) for v in by_domain.values())
alloc = {}
for d, items in by_domain.items():
    alloc[d] = max(MIN_PER_DOMAIN, round(TARGET * len(items) / total))

# Adjust to hit exactly TARGET
diff = TARGET - sum(alloc.values())
# Add/remove from largest domain
largest = max(by_domain, key=lambda d: len(by_domain[d]))
alloc[largest] += diff

# Sample
subset = []
for d, n in alloc.items():
    n = min(n, len(by_domain[d]))
    subset.extend(random.sample(by_domain[d], n))

random.shuffle(subset)

os.makedirs('data', exist_ok=True)
with open('data/jervis_cmd_3300.jsonl', 'w', encoding='utf-8') as f:
    for obj in subset:
        f.write(json.dumps(obj, ensure_ascii=False) + '\n')

# Report
domains = Counter(o.get('domain') for o in subset)
print(f'Total: {len(subset)}')
print(f'Domains: {len(domains)}')
for d, c in domains.most_common():
    print(f'  {d}: {c}')
