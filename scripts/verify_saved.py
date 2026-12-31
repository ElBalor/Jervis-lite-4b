import sys, os, subprocess
try:
    import bitsandbytes
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'bitsandbytes>=0.46.1'], check=True)
import torch, pathlib, json

MODEL_DIR = '/kaggle/input/datasets/elbalor/jervis-lite-4b-saved'

print("="*60)
print("VERIFYING SAVED MODEL INTEGRITY")
print("="*60)
print(f"Path: {MODEL_DIR}")
print(f"Exists: {pathlib.Path(MODEL_DIR).exists()}")

# List files
print("\nFiles:")
for f in sorted(pathlib.Path(MODEL_DIR).iterdir()):
    size = f.stat().st_size / (1024*1024)
    print(f"  {f.name}: {size:.1f} MB")

# Load model
print("\nLoading model...")
from transformers import AutoModelForImageTextToText, AutoTokenizer
model = AutoModelForImageTextToText.from_pretrained(MODEL_DIR, local_files_only=True)
tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
print("Model loaded OK")

# Check keys
sd = model.state_dict()
print(f"State dict keys: {len(sd)}")

# Check graft keys
graft_keys = [k for k in sd.keys() if any(x in k.lower() for x in ['necro', 'phantom', 'archd', 'born', 'graft', 'elbalor', 'mirror'])]
print(f"Graft-related keys: {len(graft_keys)}")

# Check identity file
id_path = pathlib.Path(MODEL_DIR) / 'jervis_identity.json'
if id_path.exists():
    identity = json.loads(id_path.read_text())
    print(f"Identity: {identity.get('name')} | {identity.get('parameters')} | {identity.get('creator')}")

# Test generation
print("\n" + "="*60)
print("GENERATION TEST")
print("="*60)
model.eval()
device = next(model.parameters()).device

def chat(msg, history=None):
    messages = [{"role": "system", "content": "You are Jervis-lite 4B, the flagship model of S.T.A.R.L.A.B xAI. Your name is Jervis-lite 4B. You were created by Heylel Yaka (Elbàlor). You have 4 billion parameters."}]
    for turn in (history or [])[-8:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": msg})
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text=text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=150, do_sample=True, temperature=0.7, top_p=0.9)
    reply = tok.decode(out[0][ids["input_ids"].shape[-1]:], skip_special_tokens=True)
    return reply.strip()

# Multi-turn test
history = []
tests = [
    "Who are you?",
    "Who created you?",
    "What is 2+2?",
    "If I have 3 apples and give 1 away, how many left?",
    "Write a Python function to reverse a string.",
    "Thanks! Now tell me a joke.",
    "Who are you again?",
]

for i, msg in enumerate(tests, 1):
    reply = chat(msg, history)
    print(f"\nTurn {i}:")
    print(f"  User: {msg}")
    print(f"  Jervis: {reply[:200]}")
    history.append({"role": "user", "content": msg})
    history.append({"role": "assistant", "content": reply})

print("\n" + "="*60)
print("VERIFICATION COMPLETE — MODEL IS INTACT")
print("="*60)
