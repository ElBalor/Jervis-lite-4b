import sys, os, torch, pathlib, json

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

MODEL_DIR = '/kaggle/input/notebooks/elbalor/jervis-lite-4b-vl/jervis-cmd-sft'
CKPT_PATH = pathlib.Path(MODEL_DIR) / 'jervis-lite-4b-checkpoint'

print(f"Model dir: {MODEL_DIR}")
print(f"Checkpoint exists: {CKPT_PATH.exists()}")

# Check config
cfg = json.loads(pathlib.Path(MODEL_DIR, 'config.json').read_text())
print(f"Model type: {cfg.get('model_type')}")
print(f"Architectures: {cfg.get('architectures')}")

# Load tokenizer (fall back to AutoTokenizer if no preprocessor_config)
from transformers import AutoTokenizer, AutoModelForImageTextToText

tok = None
try:
    from transformers import AutoProcessor
    tok = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    print("Loaded AutoProcessor")
except Exception as e:
    print(f"AutoProcessor failed: {e}")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    print("Loaded AutoTokenizer")

# Load model (already quantized in config)
import json as _json
_cfg = _json.loads(pathlib.Path(MODEL_DIR, 'config.json').read_text())
_cfg.pop('quantization_config', None)
from transformers import AutoConfig
config = AutoConfig.from_pretrained(MODEL_DIR, local_files_only=True)
config.quantization_config = None

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_DIR,
    config=config,
    device_map="auto",
    local_files_only=True,
    torch_dtype=torch.bfloat16,
)
print("Model loaded")

# Load checkpoint grafts
if CKPT_PATH.exists():
    ckpt = torch.load(CKPT_PATH, map_location='cpu')
    model.load_state_dict(ckpt['model_state'], strict=False)
    print(f"Loaded checkpoint (loss={ckpt.get('loss', 'N/A')})")

model.eval()
device = next(model.parameters()).device

# Get the actual tokenizer
tokenizer = tok.tokenizer if hasattr(tok, 'tokenizer') else tok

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
