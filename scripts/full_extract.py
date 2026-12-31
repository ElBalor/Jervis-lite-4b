import sys, os, torch, pathlib, json, subprocess, shutil

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'mirror-dimension', 'qsa-attention', 'necrograft', 'elbalor-neuron', 'phantom-gate', 'bitsandbytes>=0.46.1'], check=False)

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

ORIG_DIR = '/kaggle/input/datasets/hylelyaka/jervis-lite'
CKPT_PATH = '/kaggle/input/notebooks/elbalor/jervis-lite-4b-vl/jervis-cmd-sft/jervis-lite-4b-checkpoint'
OUT_DIR = '/kaggle/working/jervis-lite-4b-full'

from jervis.brain import build_brain

# Load model from original folder (has all .pt files)
print("Loading model from original folder (has all graft .pt files)...")
brain, desc = build_brain('hf', ORIG_DIR, local_files_only=True, quantize_base=True)
print(f"Brain: {desc}")
print(f"Phantom branches: {len(getattr(brain, 'phantom_branches', []))}")
print(f"ArchD branches: {len(getattr(brain, 'archd_branches', []))}")

model = brain.model
tok = brain.tok

# Load checkpoint (has trained born_head + complex_graft)
ckpt = torch.load(CKPT_PATH, map_location='cpu')
state = ckpt['model_state']

# Create output dir by copying original folder (has all .pt files + base model)
if pathlib.Path(OUT_DIR).exists():
    shutil.rmtree(OUT_DIR)
shutil.copytree(ORIG_DIR, OUT_DIR)
print("Copied original model folder (base + all .pt files)")

# Overwrite tokenizer/config
tok.save_pretrained(OUT_DIR)
model.config.save_pretrained(OUT_DIR)
print("Tokenizer + config updated")

# 1. Extract trained Born head from checkpoint -> overwrite born_head.pt
print("Extracting trained Born head...")
born_meta = {
    "down": {"weight": state['lm_head.down.weight']},
    "up": {"weight": state['lm_head.up.weight']},
    "alpha": state['lm_head.alpha'],
}
torch.save(born_meta, pathlib.Path(OUT_DIR) / 'born_head.pt')
print("  born_head.pt overwritten (TRAINED)")

# 2. Extract trained QSA complex graft from checkpoint -> overwrite complex_graft.pt
print("Extracting trained QSA complex graft...")
adapter_layers = []
for k in state.keys():
    if '.adapter.' in k:
        parts = k.split('.')
        for i, p in enumerate(parts):
            if p == 'layers':
                layer_idx = int(parts[i+1])
                if layer_idx not in adapter_layers:
                    adapter_layers.append(layer_idx)
                break
adapter_layers = sorted(adapter_layers)

layer_states = {}
for layer_idx in adapter_layers:
    prefix = f'model.language_model.layers.{layer_idx}.adapter.'
    layer_state = {}
    for k, v in state.items():
        if k.startswith(prefix):
            rel_key = k[len(prefix):]
            if rel_key in ('gqa.k_proj.weight', 'gqa.v_proj.weight') and v.shape[0] == 640:
                pad = torch.zeros(640, v.shape[1], dtype=v.dtype, device=v.device)
                v = torch.cat([v, pad], dim=0)
            layer_state[rel_key] = v
    seq_idx = adapter_layers.index(layer_idx)
    layer_states[f'layer{seq_idx}'] = layer_state

complex_meta = {
    "n_heads": 32,
    "n_kv_heads": 8,
    "count": len(adapter_layers),
    "memory_window": 1024,
    "state": layer_states,
}
torch.save(complex_meta, pathlib.Path(OUT_DIR) / 'complex_graft.pt')
print(f"  complex_graft.pt overwritten (TRAINED, {len(adapter_layers)} layers)")

# phantom_gate.pt and archd_branch.pt already copied from original
print("  phantom_gate.pt: from original (trained if existed during training)")
print("  archd_branch.pt: from original (trained if existed during training)")

# identity
identity = {
    "name": "Jervis-lite 4B",
    "version": "4B",
    "parameters": "4 billion",
    "creator": "Elbàlor",
    "creator_full_name": "Heylel Yaka",
    "company": "S.T.A.R.L.A.B xAI",
    "architecture": "Qwen3-VL-4B + NecroGraft + Phantom Gate + Mirror Dimension + Elbàlor Neuron + QSA",
    "training": "CMD-SFT on 22,526 examples (32 domains)",
    "quantized": True,
}
(pathlib.Path(OUT_DIR) / 'jervis_identity.json').write_text(json.dumps(identity, indent=2))

# README
readme = """# Jervis-lite 4B

Flagship model of S.T.A.R.L.A.B xAI. Created by Heylel Yaka (Elbàlor, The Digital Necromancer).

## Architecture
- Base: Qwen3-VL-4B-Instruct (4-bit quantized)
- Grafts: NecroGraft (Born head), QSA Complex Adapter (layers 32-35), Elbàlor Neuron, Phantom Gate, ArchD
- Training: Causal Memory Distillation (CMD-SFT) on 22,526 examples across 32 domains

## Usage
```python
from jervis.brain import build_brain
brain, desc = build_brain('hf', '/path/to/jervis-lite-4b-full', local_files_only=True, quantize_base=True)
reply = brain.answer("Hello Jervis")
```
"""
(pathlib.Path(OUT_DIR) / 'README.md').write_text(readme)

# List files
print("\n" + "="*60)
print("SAVED FILES:")
print("="*60)
for f in sorted(pathlib.Path(OUT_DIR).iterdir()):
    if f.is_file():
        size = f.stat().st_size / (1024*1024)
        print(f"  {f.name}: {size:.1f} MB")

print("\n" + "="*60)
print("COMPLETE")
print("Born head + QSA + Elbàlor neuron: TRAINED (from checkpoint)")
print("Phantom Gate + ArchD: from original (trained if existed during training)")
print("="*60)
