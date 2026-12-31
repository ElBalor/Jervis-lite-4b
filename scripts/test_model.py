import sys, os, torch, pathlib, json

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

MODEL_DIR = '/kaggle/input/notebooks/elbalor/jervis-lite-4b-vl/jervis-cmd-sft'
CKPT_PATH = pathlib.Path(MODEL_DIR) / 'jervis-lite-4b-checkpoint'

print(f"Model dir: {MODEL_DIR}")
print(f"Checkpoint exists: {CKPT_PATH.exists()}")

# Load config
config_path = pathlib.Path(MODEL_DIR) / 'config.json'
config = json.loads(config_path.read_text())
print(f"Model type: {config.get('model_type')}")
print(f"Architectures: {config.get('architectures')}")

from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

# Load config object
hf_config = AutoConfig.from_pretrained(MODEL_DIR, local_files_only=True)
# Remove quantization config to avoid bitsandbytes
hf_config.quantization_config = None

# Create model from config (no weights)
print("Creating model from config...")
model = AutoModelForImageTextToText.from_config(hf_config, torch_dtype=torch.bfloat16)
print(f"Model created: {sum(p.numel() for p in model.parameters()):,} params")

# Load checkpoint state dict
print("Loading checkpoint weights...")
ckpt = torch.load(CKPT_PATH, map_location='cpu')
state_dict = ckpt['model_state']
print(f"Checkpoint has {len(state_dict)} keys")

# Load state dict
missing, unexpected = model.load_state_dict(state_dict, strict=False)
print(f"Missing keys: {len(missing)}")
print(f"Unexpected keys: {len(unexpected)}")
if missing:
    print(f"  First 5 missing: {missing[:5]}")

# Move to GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
model.eval()
print(f"Model on {device}")

# Load tokenizer
try:
    from transformers import AutoProcessor
    tok = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    tokenizer = tok.tokenizer if hasattr(tok, 'tokenizer') else tok
except Exception:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
print("Tokenizer loaded")

def generate(prompt, max_tokens=100, temp=0.7):
    inputs = tokenizer(prompt, return_tensors='pt').to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temp,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.3,
        )
    return tokenizer.decode(out[0], skip_special_tokens=True)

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
