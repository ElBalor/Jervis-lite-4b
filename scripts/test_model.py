import subprocess, sys
# Install bitsandbytes if needed
try:
    import bitsandbytes
    print(f"bitsandbytes {bitsandbytes.__version__} already installed")
except ImportError:
    print("Installing bitsandbytes...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.46.1"], check=True)
    print("Installed")

import torch, pathlib, json, os
sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

import shutil
SRC_DIR = '/kaggle/input/notebooks/elbalor/jervis-lite-4b-vl/jervis-cmd-sft'
MODEL_DIR = '/kaggle/working/jervis-cmd-sft-copy'
if not pathlib.Path(MODEL_DIR).exists():
    shutil.copytree(SRC_DIR, MODEL_DIR)
    print(f'Copied model to {MODEL_DIR}')
CKPT_PATH = pathlib.Path(MODEL_DIR) / 'jervis-lite-4b-checkpoint'

print(f"Model dir: {MODEL_DIR}")
print(f"Checkpoint exists: {CKPT_PATH.exists()}")

from jervis.brain import build_brain

import json as _json
# Create minimal preprocessor_config.json if missing
_pp = pathlib.Path(MODEL_DIR) / 'preprocessor_config.json'
if not _pp.exists():
    _pp.write_text(_json.dumps({'image_processor_type': 'Qwen2VLImageProcessor', 'size': {'shortest_edge': 56, 'longest_edge': 28*28*1280}}))
    print('Created preprocessor_config.json')

brain, desc = build_brain('hf', MODEL_DIR, local_files_only=True, quantize_base=True)
print(f"Brain: {desc}")

# Load checkpoint grafts (strict=False to handle graft weights)
ckpt = torch.load(CKPT_PATH, map_location='cpu')
brain.model.load_state_dict(ckpt['model_state'], strict=False)
print(f"Loaded checkpoint")

tok = brain.tokenizer
model = brain.model
device = next(model.parameters()).device
model.eval()

def generate(prompt, max_tokens=100, temp=0.7):
    inputs = tok(prompt, return_tensors='pt').to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temp,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.3,
        )
    return tok.decode(out[0], skip_special_tokens=True)

# Test 1: Identity
print("\n" + "="*60)
print("TEST 1: Identity")
print("="*60)
prompt = "You are Jervis, a helpful AI assistant. Who are you?"
resp = generate(prompt)
print(f"Prompt: {prompt}")
print(f"Response: {resp}")

# Test 2: Repetition check
print("\n" + "="*60)
print("TEST 2: Repetition check")
print("="*60)
prompt = "You are Jervis. Explain what 2+2 is."
resp = generate(prompt, max_tokens=200)
print(f"Prompt: {prompt}")
print(f"Response: {resp}")
words = resp.split()
if len(words) > 10:
    phrases = [' '.join(words[i:i+5]) for i in range(len(words)-4)]
    from collections import Counter
    c = Counter(phrases)
    repeats = [p for p, n in c.items() if n > 1]
    if repeats:
        print(f"WARNING: Repetition detected: {repeats[:3]}")
    else:
        print("OK: No repetition detected")

# Test 3: Reasoning
print("\n" + "="*60)
print("TEST 3: Basic reasoning")
print("="*60)
prompt = "You are Jervis. If I have 3 apples and give 1 away, how many do I have?"
resp = generate(prompt, max_tokens=100)
print(f"Prompt: {prompt}")
print(f"Response: {resp}")

print("\n" + "="*60)
print("TESTS COMPLETE")
print("="*60)
