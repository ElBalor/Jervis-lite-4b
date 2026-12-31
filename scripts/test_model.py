import sys, os, torch, pathlib

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

# The model folder (has config.json)
MODEL_DIR = '/kaggle/input/notebooks/elbalor/jervis-lite-4b-vl/jervis-cmd-sft'
BASE_PATH = MODEL_DIR

# Checkpoint is inside the model folder
CKPT_PATH = pathlib.Path(MODEL_DIR) / 'jervis-lite-4b-checkpoint'

print(f"Model dir: {MODEL_DIR}")
print(f"Config exists: {pathlib.Path(MODEL_DIR, 'config.json').exists()}")
print(f"Checkpoint exists: {CKPT_PATH.exists()}")

from jervis.brain import build_brain

brain, desc = build_brain('hf', BASE_PATH, local_files_only=True, quantize_base=True)
print(f"Brain: {desc}")

if CKPT_PATH.exists():
    ckpt = torch.load(CKPT_PATH, map_location='cpu')
    brain.model.load_state_dict(ckpt['model_state'], strict=False)
    print(f"Loaded checkpoint (loss={ckpt.get('loss', 'N/A')})")
else:
    print("WARNING: No checkpoint found, using base model only")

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
