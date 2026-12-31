import sys, os, subprocess
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'mirror-dimension', 'qsa-attention', 'necrograft', 'elbalor-neuron', 'phantom-gate'], check=False)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'bitsandbytes>=0.46.1'], check=False)
import torch, pathlib, json

# Install bitsandbytes
try:
    import bitsandbytes
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.46.1"], check=True)

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

from jervis.brain import build_brain

# Load model
brain, desc = build_brain('hf', 'Qwen/Qwen3-VL-4B-Instruct', local_files_only=False, quantize_base=True)
model_keys = sorted(brain.model.state_dict().keys())

# Load checkpoint
ckpt = torch.load('/kaggle/input/notebooks/elbalor/jervis-lite-4b-vl/jervis-cmd-sft/jervis-lite-4b-checkpoint', map_location='cpu')
ckpt_keys = sorted(ckpt['model_state'].keys())

# Save both
pathlib.Path('/kaggle/working/model_keys.txt').write_text('\n'.join(model_keys))
pathlib.Path('/kaggle/working/ckpt_keys.txt').write_text('\n'.join(ckpt_keys))

print(f"Model keys: {len(model_keys)}")
print(f"Checkpoint keys: {len(ckpt_keys)}")

# Find keys that are in checkpoint but not model (the grafts)
model_set = set(model_keys)
ckpt_set = set(ckpt_keys)
unexpected = ckpt_set - model_set
matched = ckpt_set & model_set

print(f"Matched: {len(matched)}")
print(f"Unexpected (ckpt only): {len(unexpected)}")

# Show graft-like keys from checkpoint
print("\n=== Sample unexpected keys (first 30) ===")
for k in list(sorted(unexpected))[:30]:
    print(f"  {k}")

# Show model keys that contain graft-like names
print("\n=== Model keys containing graft-like names ===")
graft_like = [k for k in model_keys if any(x in k.lower() for x in ['necro', 'phantom', 'archd', 'born', 'graft', 'elbalor', 'mirror', 'complex', 'eternal'])]
print(f"Found: {len(graft_like)}")
for k in graft_like[:30]:
    print(f"  {k}")
