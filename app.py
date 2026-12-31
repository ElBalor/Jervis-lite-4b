import os, sys, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradio as gr
from jervis.brain import build_brain, extract_thinking
from jervis.persona import sanitize

MODEL_DIR = os.environ.get("MODEL_DIR", "/kaggle/working/jervis-lite-4b-final")

print("Loading Jervis-lite 4B...")
brain, desc = build_brain('hf', MODEL_DIR, local_files_only=True, quantize_base=True)
print(f"Loaded: {desc}")

def respond(message, history):
    chat_history = []
    for h in history:
        chat_history.append({"role": "user", "content": h[0]})
        chat_history.append({"role": "assistant", "content": h[1]})
    # Causal neuron: populate C_do before generating
    try:
        brain.record_causal_intervention("question", message[:64])
    except Exception:
        pass
    reply = brain.answer(message, history=chat_history)
    return reply

demo = gr.ChatInterface(
    respond,
    title="Jervis-lite 4B",
    description="Jervis-lite 4B — 4 billion parameters, made by Heylel Yaka (Elbàlor), S.T.A.R.L.A.B xAI. Full architecture: QSA + Phantom Gate + Elbàlor Neuron + Mirror Dimension + Eternal KV.",
    examples=[
        "Who are you?",
        "What is 2+2?",
        "Write a Python function to reverse a string.",
        "What is the capital of France?",
        "Tell me a joke.",
    ],
)

if __name__ == "__main__":
    demo.launch(share=True, server_name="0.0.0.0")
