import sys, os, torch, pathlib, json, subprocess

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'mirror-dimension', 'qsa-attention', 'necrograft', 'elbalor-neuron', 'phantom-gate', 'bitsandbytes>=0.46.1'], check=False)

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

MODEL_DIR = '/kaggle/working/jervis-lite-4b-final'

from jervis.brain import build_brain

print("Loading model with ALL grafts...")
brain, desc = build_brain('hf', MODEL_DIR, local_files_only=True, quantize_base=True)
print(f"Brain: {desc}\n")

# Multi-turn conversation
messages = [
    "Hello Jervis, how are you?",
    "What is your name?",
    "Who made you?",
    "Can you remember what I asked you first?",
    "What is 15% of 200?",
    "Tell me about quantum self-attention.",
    "What is the capital of France?",
    "If all cats are animals and Felix is a cat, is Felix an animal?",
    "Write a Python function to reverse a string.",
    "Do you remember my name? I told you earlier.",
    "What did we talk about so far?",
]

print("="*80)
print("MULTI-TURN CONVERSATION")
print("="*80)

history = []
for i, msg in enumerate(messages, 1):
    print(f"\n[Turn {i}] You: {msg}")
    reply = brain.answer(msg, history=history)
    print(f"Jervis: {reply}")
    history.append({"role": "user", "content": msg})
    history.append({"role": "assistant", "content": reply})

print("\n" + "="*80)
print("CONVERSATION COMPLETE")
print("="*80)
