import sys, os, torch, pathlib, subprocess

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'bitsandbytes>=0.46.1'], check=False)

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

MODEL_DIR = '/kaggle/working/jervis-lite-4b-full'

from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_DIR, quantization_config=bnb_config, device_map="auto",
    max_memory={0: "7GiB", 1: "7GiB"}, local_files_only=True)
tok = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)

print("Base model loaded (no grafts)")
model.eval()

# Test generation
inputs = tok(text="Who are you?", return_tensors="pt").to("cuda:0")
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=50, do_sample=True, temperature=0.7)
print("Generated:", tok.decode(out[0], skip_special_tokens=True))
