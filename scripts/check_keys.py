import sys, torch, pathlib
sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

from jervis.brain import build_brain
brain, desc = build_brain('hf', 'Qwen/Qwen3-VL-4B-Instruct', local_files_only=False, quantize_base=True)

ckpt = torch.load('/kaggle/input/notebooks/elbalor/jervis-lite-4b-vl/jervis-cmd-sft/jervis-lite-4b-checkpoint', map_location='cpu')
ckpt_keys = set(ckpt['model_state'].keys())
model_keys = set(brain.model.state_dict().keys())

# Find graft keys in checkpoint (keys not in base model)
base_only = model_keys - ckpt_keys
ckpt_only = ckpt_keys - model_keys
matched = model_keys & ckpt_keys

print(f"Model keys: {len(model_keys)}")
print(f"Checkpoint keys: {len(ckpt_keys)}")
print(f"Matched: {len(matched)}")
print(f"Model-only (missing from ckpt): {len(base_only)}")
print(f"Ckpt-only (unexpected): {len(ckpt_only)}")

# Show some ckpt-only keys (these are the grafts)
print("\nSample ckpt-only keys (grafts not loaded):")
for k in list(ckpt_only)[:20]:
    print(f"  {k}: {ckpt['model_state'][k].shape}")

print("\nSample model graft-related keys:")
graft_model = [k for k in model_keys if any(x in k.lower() for x in ['necro', 'phantom', 'archd', 'born', 'graft', 'elbalor', 'mirror'])]
print(f"  Found {len(graft_model)} graft keys in model")
for k in graft_model[:20]:
    print(f"  {k}")
