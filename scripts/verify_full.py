import sys, os, torch, pathlib, json, subprocess

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'mirror-dimension', 'qsa-attention', 'necrograft', 'elbalor-neuron', 'phantom-gate', 'bitsandbytes>=0.46.1'], check=False)

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

MODEL_DIR = '/kaggle/working/jervis-lite-4b-full'

from jervis.brain import build_brain

print("Loading model with ALL grafts...")
brain, desc = build_brain('hf', MODEL_DIR, local_files_only=True, quantize_base=True)
print(f"Brain: {desc}")
print(f"Phantom branches: {len(getattr(brain, 'phantom_branches', []))}")
print(f"ArchD branches: {len(getattr(brain, 'archd_branches', []))}")

# Check if phantom/archd weights are trained (non-zero)
print("\n=== Checking if grafts are trained ===")
phantom_file = pathlib.Path(MODEL_DIR) / 'phantom_gate.pt'
if phantom_file.exists():
    meta = torch.load(phantom_file, map_location='cpu')
    # Check if weights are non-zero
    for k, v in meta['state']['branch0'].items():
        if 'weight' in k:
            nonzero = (v != 0).sum().item()
            total = v.numel()
            print(f"  phantom branch0 {k}: {nonzero}/{total} non-zero ({100*nonzero/total:.1f}%)")
            break

archd_file = pathlib.Path(MODEL_DIR) / 'archd_branch.pt'
if archd_file.exists():
    meta = torch.load(archd_file, map_location='cpu')
    print(f"  archd_branch.pt keys: {list(meta.keys())}")
    if 'state' in meta:
        print(f"  archd state type: {type(meta['state'])}")
        if isinstance(meta['state'], list):
            print(f"  archd state list len: {len(meta['state'])}")
            for k, v in meta['state'][0].items():
                if 'weight' in k:
                    nonzero = (v != 0).sum().item()
                    total = v.numel()
                    print(f"  archd branch0 {k}: {nonzero}/{total} non-zero ({100*nonzero/total:.1f}%)")
                    break
        elif isinstance(meta['state'], dict):
            for k in list(meta['state'].keys())[:3]:
                print(f"  archd state key: {k}")
    # Check born_head alpha
    born_file = pathlib.Path(MODEL_DIR) / 'born_head.pt'
    if born_file.exists():
        bmeta = torch.load(born_file, map_location='cpu')
        alpha = bmeta['alpha']
        print(f"  born_head alpha: {alpha.item():.6f} (init was 0.05, trained if different)")

# Check born_head
born_file = pathlib.Path(MODEL_DIR) / 'born_head.pt'
if born_file.exists():
    meta = torch.load(born_file, map_location='cpu')
    alpha = meta['alpha']
    print(f"  born_head alpha: {alpha.item():.6f} (trained if != 0.05)")

# Check complex_graft
cg_file = pathlib.Path(MODEL_DIR) / 'complex_graft.pt'
if cg_file.exists():
    meta = torch.load(cg_file, map_location='cpu')
    # Check if neuron weights are non-zero
    for k, v in meta['state']['layer0'].items():
        if 'neuron.core.C_real' in k:
            nonzero = (v != 0).sum().item()
            total = v.numel()
            print(f"  neuron C_real: {nonzero}/{total} non-zero ({100*nonzero/total:.1f}%)")
            break

# Test generation
print("\n" + "="*60)
print("GENERATION TEST WITH FULL ARCHITECTURE")
print("="*60)

tests = [
    "Who are you?",
    "Who created you?",
    "What is 2+2?",
    "If I have 3 apples and give 1 away, how many left?",
    "Write a Python function to reverse a string.",
    "Are you ChatGPT?",
]

history = []
for i, msg in enumerate(tests, 1):
    reply = brain.answer(msg, history=history)
    print(f"\nTurn {i}: {msg}")
    print(f"  Jervis: {reply[:200]}")
    history.append({"role": "user", "content": msg})
    history.append({"role": "assistant", "content": reply})

print("\n" + "="*60)
print("VERIFICATION COMPLETE")
print("="*60)
