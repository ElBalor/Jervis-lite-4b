import sys, os, torch, pathlib, json, subprocess, shutil

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

# Install bitsandbytes if needed
try:
    import bitsandbytes
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.46.1"], check=True)

from jervis.brain import build_brain

CKPT_PATH = '/kaggle/input/notebooks/elbalor/jervis-lite-4b-vl/jervis-cmd-sft/jervis-lite-4b-checkpoint'
SAVE_DIR = '/kaggle/working/jervis-lite-4b-saved'

print("Loading base model + attaching grafts via build_brain...")
brain, desc = build_brain('hf', 'Qwen/Qwen3-VL-4B-Instruct', local_files_only=False, quantize_base=True)
print(f"Brain: {desc}")

# Load checkpoint (base + grafts)
ckpt = torch.load(CKPT_PATH, map_location='cpu')
missing, unexpected = brain.model.load_state_dict(ckpt['model_state'], strict=False)
print(f"Checkpoint loaded: {len(ckpt['model_state'])} keys, missing={len(missing)}, unexpected={len(unexpected)}")

model = brain.model
tok = brain.tok

# Create save dir
if pathlib.Path(SAVE_DIR).exists():
    shutil.rmtree(SAVE_DIR)
pathlib.Path(SAVE_DIR).mkdir(parents=True)
print(f"Save dir: {SAVE_DIR}")

# 1. Save model weights as safetensors (base + grafts in one file)
print("Saving model weights (safetensors)...")
model.save_pretrained(SAVE_DIR, safe_serialization=True)
print("  Model saved")

# 2. Save tokenizer
print("Saving tokenizer...")
tok.save_pretrained(SAVE_DIR)
print("  Tokenizer saved")

# 3. Save config
print("Saving config...")
model.config.save_pretrained(SAVE_DIR)
print("  Config saved")

# 4. Create preprocessor_config.json
_pp = pathlib.Path(SAVE_DIR) / 'preprocessor_config.json'
if not _pp.exists():
    _pp.write_text(json.dumps({'image_processor_type': 'Qwen2VLImageProcessor', 'size': {'shortest_edge': 56, 'longest_edge': 28*28*1280}}))
    print("  preprocessor_config.json created")

# 5. Save identity metadata
identity = {
    "name": "Jervis-lite 4B",
    "version": "4B",
    "parameters": "4 billion",
    "creator": "Elbàlor",
    "creator_full_name": "Heylel Yaka",
    "company": "S.T.A.R.L.A.B xAI",
    "architecture": "Qwen3-VL-4B + NecroGraft + Phantom Gate + Mirror Dimension + Elbàlor Neuron + QSA",
    "training": "CMD-SFT on 22,526 examples (32 domains)",
}
(pathlib.Path(SAVE_DIR) / 'jervis_identity.json').write_text(json.dumps(identity, indent=2))
print("  jervis_identity.json saved")

# 6. Save README
readme = """# Jervis-lite 4B

Flagship model of S.T.A.R.L.A.B xAI. Created by Heylel Yaka (Elbàlor, The Digital Necromancer).

## Architecture
- Base: Qwen3-VL-4B-Instruct (4-bit quantized)
- Grafts: NecroGraft, Phantom Gate, Mirror Dimension, Elbàlor Neuron, QSA Attention
- Training: Causal Memory Distillation (CMD-SFT) on 22,526 examples across 32 domains

## Usage
```python
from transformers import AutoModelForImageTextToText, AutoTokenizer

model = AutoModelForImageTextToText.from_pretrained("/path/to/jervis-lite-4b-saved")
tokenizer = AutoTokenizer.from_pretrained("/path/to/jervis-lite-4b-saved")
```

## Identity
- Name: Jervis-lite 4B
- Creator: Heylel Yaka (Elbàlor)
- Company: S.T.A.R.L.A.B xAI
- Parameters: 4 billion
"""
(pathlib.Path(SAVE_DIR) / 'README.md').write_text(readme)
print("  README.md saved")

# 7. List saved files
print("\n" + "="*60)
print("SAVED FILES:")
print("="*60)
for f in sorted(pathlib.Path(SAVE_DIR).iterdir()):
    size = f.stat().st_size / (1024*1024)
    print(f"  {f.name}: {size:.1f} MB")

print("\n" + "="*60)
print("SAVE COMPLETE — self-contained folder, no HuggingFace needed")
print("="*60)
