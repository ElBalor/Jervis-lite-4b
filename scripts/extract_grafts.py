import sys, os, torch, pathlib, json, subprocess

# Install packages
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'mirror-dimension', 'qsa-attention', 'necrograft', 'elbalor-neuron', 'phantom-gate', 'bitsandbytes>=0.46.1'], check=False)

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

from jervis.brain import build_brain

# Load model (to get graft structure)
brain, desc = build_brain('hf', 'Qwen/Qwen3-VL-4B-Instruct', local_files_only=False, quantize_base=True)
model_keys = set(brain.model.state_dict().keys())

# Load checkpoint
ckpt = torch.load('/kaggle/input/notebooks/elbalor/jervis-lite-4b-vl/jervis-cmd-sft/jervis-lite-4b-checkpoint', map_location='cpu')
ckpt_keys = set(ckpt['model_state'].keys())

# Find unexpected keys (graft keys)
unexpected = sorted(ckpt_keys - model_keys)
print(f"Total unexpected (graft) keys: {len(unexpected)}")

# Group by prefix
from collections import defaultdict
groups = defaultdict(list)
for k in unexpected:
    # Get top-level group
    if k.startswith('lm_head.'):
        groups['born_head'].append(k)
    elif '.adapter.' in k:
        # Extract layer number
        parts = k.split('.')
        layer_idx = None
        for i, p in enumerate(parts):
            if p == 'layers':
                layer_idx = parts[i+1]
                break
        groups[f'adapter_layer_{layer_idx}'].append(k)
    else:
        groups['other'].append(k)

for group, keys in groups.items():
    print(f"\n=== {group}: {len(keys)} keys ===")
    for k in keys[:10]:
        print(f"  {k}: {ckpt['model_state'][k].shape} {ckpt['model_state'][k].dtype}")
    if len(keys) > 10:
        print(f"  ... and {len(keys)-10} more")

# Save unexpected keys list
pathlib.Path('/kaggle/working/unexpected_keys.txt').write_text('\n'.join(unexpected))
print(f"\nSaved unexpected keys to /kaggle/working/unexpected_keys.txt")
