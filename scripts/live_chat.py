import sys, os, torch, pathlib, json, subprocess

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'mirror-dimension', 'qsa-attention', 'necrograft', 'elbalor-neuron', 'phantom-gate', 'bitsandbytes>=0.46.1'], check=False)

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

MODEL_DIR = '/kaggle/working/jervis-lite-4b-final'

from jervis.brain import build_brain

print("Loading model with ALL grafts...")
brain, desc = build_brain('hf', MODEL_DIR, local_files_only=True, quantize_base=True)
print(f"Brain: {desc}\n")

def chat(msg, history):
    return brain.answer(msg, history=history)

history = []
print("Chat with Jervis (type 'quit' to exit):\n")
while True:
    msg = input("You: ")
    if msg.lower() in ('quit', 'exit', 'q'):
        break
    reply = chat(msg, history)
    print(f"Jervis: {reply}\n")
    history.append({"role": "user", "content": msg})
    history.append({"role": "assistant", "content": reply})
