import sys, os, torch, pathlib

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

from jervis.brain import build_brain

# Load from saved dataset (no HF)
MODEL_DIR = '/kaggle/input/datasets/elbalor/jervis-lite-4b-saved'
print(f"Loading from {MODEL_DIR}...")
brain, desc = build_brain('hf', MODEL_DIR, local_files_only=True, quantize_base=True)
print(f"Brain: {desc}")

# Multi-turn conversation
print("\n" + "="*60)
print("MULTI-TURN CHAT TEST")
print("="*60)

messages = []
turns = [
    "Hello Jervis, who are you?",
    "What can you help me with?",
    "Tell me about your creator.",
    "What's 15% of 200?",
    "Write me a Python function to check if a number is prime.",
    "Thanks, that was helpful!",
    "Now tell me a joke.",
    "Who are you again?",
]

for i, user_msg in enumerate(turns, 1):
    print(f"\n--- Turn {i} ---")
    print(f"User: {user_msg}")
    reply = brain.answer(user_msg)
    print(f"Jervis: {reply}")
    messages.append({"role": "user", "content": user_msg})
    messages.append({"role": "assistant", "content": reply})

print("\n" + "="*60)
print("MULTI-TURN TEST COMPLETE")
print("="*60)
