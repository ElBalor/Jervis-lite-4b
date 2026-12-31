import sys, os, torch, pathlib, json, subprocess, shutil

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'mirror-dimension', 'qsa-attention', 'necrograft', 'elbalor-neuron', 'phantom-gate', 'bitsandbytes>=0.46.1'], check=False)

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

from jervis.brain import build_brain

CKPT_PATH = '/kaggle/input/notebooks/elbalor/jervis-lite-4b-vl/jervis-cmd-sft/jervis-lite-4b-checkpoint'
OUT_DIR = '/kaggle/working/jervis-lite-4b-complete'

brain, desc = build_brain('hf', 'Qwen/Qwen3-VL-4B-Instruct', local_files_only=False, quantize_base=True)
model = brain.model

ckpt = torch.load(CKPT_PATH, map_location='cpu')
state = ckpt['model_state']

if pathlib.Path(OUT_DIR).exists():
    shutil.rmtree(OUT_DIR)
pathlib.Path(OUT_DIR).mkdir(parents=True)

print("Saving base model...")
model.save_pretrained(OUT_DIR, safe_serialization=True)
brain.tok.save_pretrained(OUT_DIR)
model.config.save_pretrained(OUT_DIR)
print("Base model saved")

print("Extracting Born head...")
born_meta = {
    "down": {"weight": state['lm_head.down.weight']},
    "up": {"weight": state['lm_head.up.weight']},
    "alpha": state['lm_head.alpha'],
}
torch.save(born_meta, pathlib.Path(OUT_DIR) / 'born_head.pt')
print("  born_head.pt saved")

print("Extracting QSA complex graft...")
cfg = model.config
text_cfg = getattr(cfg, 'text_config', cfg)
hs = getattr(text_cfg, 'hidden_size', 2560)
n_heads = getattr(text_cfg, 'num_attention_heads', 32)
# n_kv_heads from checkpoint: k_proj shape [640, 2560], head_dim=80, so 640/80=8
n_kv_heads = 8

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
print(f"  Adapter layers: {adapter_layers}")
num_upper = len(adapter_layers)
memory_window = 1024

layer_states = {}
for layer_idx in adapter_layers:
    prefix = f'model.language_model.layers.{layer_idx}.adapter.'
    layer_state = {}
    for k, v in state.items():
        if k.startswith(prefix):
            rel_key = k[len(prefix):]
            layer_state[rel_key] = v
    seq_idx = adapter_layers.index(layer_idx)
    layer_states[f'layer{seq_idx}'] = layer_state

complex_meta = {
    "n_heads": n_heads,
    "n_kv_heads": n_kv_heads,
    "count": num_upper,
    "memory_window": memory_window,
    "state": layer_states,
}
torch.save(complex_meta, pathlib.Path(OUT_DIR) / 'complex_graft.pt')
print(f"  complex_graft.pt saved ({num_upper} layers)")

pp = pathlib.Path(OUT_DIR) / 'preprocessor_config.json'
if not pp.exists():
    pp.write_text(json.dumps({'image_processor_type': 'Qwen2VLImageProcessor', 'size': {'shortest_edge': 56, 'longest_edge': 28*28*1280}}))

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

readme = """# Jervis-lite 4B

Flagship model of S.T.A.R.L.A.B xAI. Created by Heylel Yaka (Elbàlor, The Digital Necromancer).

## Architecture
- Base: Qwen3-VL-4B-Instruct (4-bit quantized)
- Grafts: NecroGraft (Born head), QSA Complex Adapter (layers 32-35), Elbàlor Neuron
- Training: Causal Memory Distillation (CMD-SFT) on 22,526 examples across 32 domains

## Usage
```python
from jervis.brain import build_brain
brain, desc = build_brain('hf', '/path/to/jervis-lite-4b-complete', local_files_only=True, quantize_base=True)
reply = brain.answer("Hello Jervis")
```

## Identity
- Name: Jervis-lite 4B
- Creator: Heylel Yaka (Elbàlor)
- Company: S.T.A.R.L.A.B xAI
- Parameters: 4 billion
"""
(pathlib.Path(OUT_DIR) / 'README.md').write_text(readme)

print("\n" + "="*60)
print("SAVED FILES:")
print("="*60)
for f in sorted(pathlib.Path(OUT_DIR).iterdir()):
    size = f.stat().st_size / (1024*1024)
    print(f"  {f.name}: {size:.1f} MB")

print("\n" + "="*60)
print("EXTRACTION COMPLETE")
print("="*60)
