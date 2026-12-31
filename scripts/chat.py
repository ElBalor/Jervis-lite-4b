import sys, os, torch, pathlib, json, subprocess

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'mirror-dimension', 'qsa-attention', 'necrograft', 'elbalor-neuron', 'phantom-gate', 'bitsandbytes>=0.46.1'], check=False)

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

MODEL_DIR = '/kaggle/working/jervis-lite-4b-final'

from jervis.brain import build_brain

print("Loading model with ALL grafts...")
brain, desc = build_brain('hf', MODEL_DIR, local_files_only=True, quantize_base=True)
print(f"Brain: {desc}")
print("Type your message. 'quit' to exit, 'save' to save Eternal KV diary.\n")

history = []
while True:
    try:
        user_input = input("You: ").strip()
    except EOFError:
        break
    if user_input.lower() in ('quit', 'exit', 'q'):
        break
    if user_input.lower() == 'save':
        # Save Eternal KV diaries
        if hasattr(brain, 'save_memory'):
            brain.save_memory()
            print("Memory saved.")
        else:
            print("No save_memory method found.")
        continue
    if not user_input:
        continue
    
    reply = brain.answer(user_input, history=history)
    print(f"\nJervis: {reply}\n")
    
    history.append({"role": "user", "content": user_input})
    history.append({"role": "assistant", "content": reply})
