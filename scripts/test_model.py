import sys, os, torch, pathlib, json

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

# The checkpoint is a single .pt file with full model state
CKPT_PATH = '/kaggle/input/notebooks/elbalor/jervis-lite-4b-vl/jervis-cmd-sft/jervis-lite-4b-checkpoint'

print(f"Checkpoint: {CKPT_PATH}")
print(f"Exists: {pathlib.Path(CKPT_PATH).exists()}")

# Load checkpoint to get config info
ckpt = torch.load(CKPT_PATH, map_location='cpu')
print(f"Checkpoint keys: {list(ckpt.keys())}")
print(f"Loss: {ckpt.get('loss', 'N/A')}")
print(f"Step: {ckpt.get('step', 'N/A')}")

# We need the base model architecture. Check if it's in the notebook output
base_candidates = [
    '/kaggle/input/notebooks/elbalor/jervis-lite-4b-vl/Jervis-lite-4b',
]
# Also check for any model files
import glob
for root, dirs, files in os.walk('/kaggle/input/notebooks/elbalor/jervis-lite-4b-vl'):
    for f in files:
        if f.endswith('.safetensors') or f.endswith('.bin') or f == 'config.json':
            print(f"  Found: {os.path.join(root, f)}")
            break
    if any(f.endswith('.safetensors') or f.endswith('.bin') for f in files):
        print(f"  Model files in: {root}")
        break

print("\nCheckpoint loaded successfully. To test generation, we need the base model architecture.")
print("The checkpoint contains full model_state. Loading architecture from config...")

# Try to build model from checkpoint
# First, check if we can find the base model
base_path = None
for root, dirs, files in os.walk('/kaggle/input'):
    if 'config.json' in files and 'model.safetensors' in files or 'pytorch_model.bin' in files:
        base_path = root
        print(f"Found base model at: {root}")
        break

if base_path is None:
    # Check for safetensors index
    for root, dirs, files in os.walk('/kaggle/input'):
        if any(f.endswith('.safetensors') for f in files):
            base_path = root
            print(f"Found safetensors at: {root}")
            break

if base_path:
    print(f"Using base model: {base_path}")
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
    config = AutoConfig.from_pretrained(base_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(base_path, local_files_only=True, device_map="auto")
    model.load_state_dict(ckpt['model_state'], strict=False)
    tok = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    
    device = next(model.parameters()).device
    model.eval()
    
    def generate(prompt, max_tokens=100):
        inputs = tok(prompt, return_tensors='pt').to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_tokens, temperature=0.7, do_sample=True, top_p=0.9, repetition_penalty=1.3)
        return tok.decode(out[0], skip_special_tokens=True)
    
    # Test
    print("\n" + "="*60)
    prompt = "You are Jervis. Who are you?"
    print(f"Prompt: {prompt}")
    print(f"Response: {generate(prompt)}")
    
    print("\n" + "="*60)
    prompt = "You are Jervis. If I have 3 apples and give 1 away, how many do I have?"
    print(f"Prompt: {prompt}")
    print(f"Response: {generate(prompt)}")
else:
    print("Could not find base model weights. The checkpoint has full model_state but we need the architecture.")
    print("You may need to download Qwen3-VL-4B from HuggingFace.")
    print(f"\nCheckpoint info:")
    print(f"  Loss: {ckpt.get('loss', 'N/A')}")
    print(f"  Step: {ckpt.get('step', 'N/A')}")
    print(f"  Model state keys: {len(ckpt['model_state'])}")
