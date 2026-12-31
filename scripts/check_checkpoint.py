import torch, sys
CKPT = '/kaggle/input/notebooks/elbalor/jervis-lite-4b-vl/jervis-cmd-sft/jervis-lite-4b-checkpoint'
ckpt = torch.load(CKPT, map_location='cpu')
state = ckpt['model_state']
print("Total keys:", len(state))
# Group by prefix
from collections import Counter
prefixes = Counter()
for k in state.keys():
    # Get top-level module name
    parts = k.split('.')
    prefixes[parts[0]] += 1
print("\nTop-level prefixes:")
for p, c in prefixes.most_common():
    print(f"  {p}: {c}")
# Check specific
for term in ['phantom', 'archd', 'born', 'adapter', 'neuron', 'complex']:
    matches = [k for k in state.keys() if term in k.lower()]
    print(f"\n{term}: {len(matches)} keys")
    if matches:
        print("  first 3:", matches[:3])
