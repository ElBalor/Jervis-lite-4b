import sys, os, torch, pathlib, json, subprocess

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'mirror-dimension', 'qsa-attention', 'necrograft', 'elbalor-neuron', 'phantom-gate', 'bitsandbytes>=0.46.1'], check=False)

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

MODEL_DIR = '/kaggle/working/jervis-lite-4b-complete'

from jervis.brain import build_brain

print("Loading model with grafts...")
brain, desc = build_brain('hf', MODEL_DIR, local_files_only=True, quantize_base=True)
print(f"Brain: {desc}")

# Check grafts
print(f"\nPhantom branches: {len(getattr(brain, 'phantom_branches', []))}")
print(f"ArchD branches: {len(getattr(brain, 'archd_branches', []))}")

# Check state dict for graft keys
sd = brain.model.state_dict()
graft_keys = [k for k in sd.keys() if any(x in k.lower() for x in ['born', 'adapter', 'phantom', 'archd', 'necro', 'elbalor', 'complex'])]
print(f"Graft-related keys in model: {len(graft_keys)}")

# Check born_head
born_file = pathlib.Path(MODEL_DIR) / 'born_head.pt'
print(f"born_head.pt exists: {born_file.exists()}")
if born_file.exists():
    meta = torch.load(born_file, map_location='cpu')
    print(f"  born_head keys: {list(meta.keys())}")

# Check complex_graft
cg_file = pathlib.Path(MODEL_DIR) / 'complex_graft.pt'
print(f"complex_graft.pt exists: {cg_file.exists()}")
if cg_file.exists():
    meta = torch.load(cg_file, map_location='cpu')
    print(f"  complex_graft keys: {list(meta.keys())}")
    print(f"  layers: {list(meta['state'].keys())}")
    print(f"  n_heads: {meta['n_heads']}, n_kv_heads: {meta['n_kv_heads']}, count: {meta['count']}")

# Test generation
print("\n" + "="*60)
print("GENERATION TEST WITH GRAFTS")
print("="*60)

tests = [
    "Who are you?",
    "Who created you?",
    "What is 2+2?",
    "If I have 3 apples and give 1 away, how many left?",
    "Write a Python function to reverse a string.",
    "Hello, how are you?",
    "What is the capital of France?",
    "Are you ChatGPT?",
]

history = []
for i, msg in enumerate(tests, 1):
    reply = brain.answer(msg, history=history)
    print(f"\nTurn {i}:")
    print(f"  User: {msg}")
    print(f"  Jervis: {reply[:200]}")
    history.append({"role": "user", "content": msg})
    history.append({"role": "assistant", "content": reply})

print("\n" + "="*60)
print("TEST COMPLETE")
print("="*60)
