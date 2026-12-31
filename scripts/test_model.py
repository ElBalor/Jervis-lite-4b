import sys, os, torch, pathlib, json, subprocess, shutil

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

# Install bitsandbytes if needed
try:
    import bitsandbytes
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.46.1"], check=True)

# Copy model to writable dir
SRC_DIR = '/kaggle/input/notebooks/elbalor/jervis-lite-4b-vl/jervis-cmd-sft'
MODEL_DIR = '/kaggle/working/jervis-cmd-sft-copy'
CKPT_PATH = pathlib.Path(MODEL_DIR) / 'jervis-lite-4b-checkpoint'

if not pathlib.Path(MODEL_DIR).exists():
    shutil.copytree(SRC_DIR, MODEL_DIR)
    print(f'Copied model to {MODEL_DIR}')

# Create preprocessor_config.json if missing
_pp = pathlib.Path(MODEL_DIR) / 'preprocessor_config.json'
if not _pp.exists():
    _pp.write_text(json.dumps({'image_processor_type': 'Qwen2VLImageProcessor', 'size': {'shortest_edge': 56, 'longest_edge': 28*28*1280}}))

print(f"Model dir: {MODEL_DIR}")
print(f"Checkpoint exists: {CKPT_PATH.exists()}")

# Load checkpoint
ckpt = torch.load(CKPT_PATH, map_location='cpu')
state_dict = ckpt['model_state']
print(f"Checkpoint has {len(state_dict)} keys")

# Check if there are any full-precision (non-quantized) weights
full_prec_keys = [k for k, v in state_dict.items() if len(v.shape) > 1 or v.dtype != torch.uint8]
quant_keys = [k for k, v in state_dict.items() if len(v.shape) == 1 or v.dtype == torch.uint8]
print(f"Full-precision keys: {len(full_prec_keys)}")
print(f"Quantized/packed keys: {len(quant_keys)}")

# Show some graft keys (should be full precision)
graft_keys = [k for k in state_dict.keys() if any(x in k.lower() for x in ['necro', 'phantom', 'archd', 'born', 'graft'])]
print(f"\nGraft-related keys: {len(graft_keys)}")
for k in graft_keys[:10]:
    print(f"  {k}: {state_dict[k].shape} {state_dict[k].dtype}")

# The checkpoint has full model state but quantized base weights.
# We need to load base model from HuggingFace + graft weights from checkpoint.
# Graft keys are the trainable params (507M). Base weights are frozen anyway.
# But we need base weights for generation. Try HuggingFace.

from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
import torch

# Try to load base model
base_model_id = "Qwen/Qwen3-VL-4B-Instruct"
print(f"\nTrying to load base model from HuggingFace: {base_model_id}")
try:
    model = AutoModelForImageTextToText.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    print("Base model loaded from HuggingFace")
except Exception as e:
    print(f"Failed to load base model: {e}")
    print("\nThe checkpoint has full model state but base weights are quantized (4-bit).")
    print("To test, you need either:")
    print("  1. Internet access to download Qwen3-VL-4B-Instruct from HuggingFace")
    print("  2. The base model dataset mounted at /kaggle/input/datasets/hylelyaka/jervis-lite")
    print("\nCheckpoint info:")
    print(f"  Total keys: {len(state_dict)}")
    print(f"  Graft keys: {len(graft_keys)}")
    sys.exit(1)

# Load graft weights from checkpoint (full precision only)
graft_state = {k: v for k, v in state_dict.items() if k in graft_keys or any(x in k.lower() for x in ['necro', 'phantom', 'archd', 'born', 'graft'])}
# Also include any key that's not a base model weight
base_keys = set(model.state_dict().keys())
graft_only = {k: v for k, v in state_dict.items() if k in base_keys and v.dtype in (torch.float32, torch.bfloat16, torch.float16)}
print(f"\nLoading {len(graft_only)} full-precision weights from checkpoint...")
missing, unexpected = model.load_state_dict(graft_only, strict=False)
print(f"Missing: {len(missing)}, Unexpected: {len(unexpected)}")

# Load tokenizer
try:
    from transformers import AutoProcessor
    tok = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
    tokenizer = tok.tokenizer if hasattr(tok, 'tokenizer') else tok
except Exception:
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
print("Tokenizer loaded")

model.eval()
device = next(model.parameters()).device

def generate(prompt, max_tokens=100, temp=0.7):
    inputs = tokenizer(prompt, return_tensors='pt').to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_tokens, temperature=temp, do_sample=True, top_p=0.9, repetition_penalty=1.3)
    return tokenizer.decode(out[0], skip_special_tokens=True)

# Test
print("\n" + "="*60)
prompt = "You are Jervis. Who are you?"
print(f"Prompt: {prompt}")
print(f"Response: {generate(prompt)}")

print("\n" + "="*60)
prompt = "You are Jervis. If I have 3 apples and give 1 away, how many do I have?"
print(f"Prompt: {prompt}")
print(f"Response: {generate(prompt)}")

print("\n" + "="*60)
print("TESTS COMPLETE")
