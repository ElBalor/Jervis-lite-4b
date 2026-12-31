import sys, os, torch, pathlib, json, subprocess

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'mirror-dimension', 'qsa-attention', 'necrograft', 'elbalor-neuron', 'phantom-gate', 'bitsandbytes>=0.46.1'], check=False)

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

MODEL_DIR = '/kaggle/working/jervis-lite-4b-complete'

# Load base model
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_DIR, quantization_config=bnb_config, device_map="auto",
    max_memory={0: "7GiB", 1: "7GiB"}, local_files_only=True)
tok = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)

print(f"Base model loaded. Keys: {len(model.state_dict())}")

# Load born head
born_file = pathlib.Path(MODEL_DIR) / 'born_head.pt'
if born_file.exists():
    from jervis.born import GraftedBornHead
    meta = torch.load(born_file, map_location='cpu')
    vocab = model.get_output_embeddings().weight.shape[0]
    hs = getattr(model.config, 'hidden_size', None) or getattr(getattr(model.config, 'text_config', None), 'hidden_size', None)
    head = GraftedBornHead(model.lm_head, hs, vocab)
    head.down.load_state_dict(meta['down'])
    head.up.load_state_dict(meta['up'])
    with torch.no_grad():
        head.alpha.copy_(meta['alpha'])
    model.lm_head = head
    model.lm_head.to(device='cuda:0')
    print("Born head loaded")

# Load complex graft
cg_file = pathlib.Path(MODEL_DIR) / 'complex_graft.pt'
if cg_file.exists():
    from qsa.complex_gqa import apply_complex_graft
    meta = torch.load(cg_file, map_location='cpu')
    hs = getattr(model.config, 'hidden_size', None) or getattr(getattr(model.config, 'text_config', None), 'hidden_size', None)
    print(f"n_heads={meta['n_heads']}, n_kv_heads={meta['n_kv_heads']}, count={meta['count']}")
    import torch.nn as _nn
    _found = []
    def _rec(m):
        if isinstance(m, _nn.ModuleList) and len(m) > 0:
            first = m[0]
            if (hasattr(first, 'self_attn') or hasattr(first, 'attention') or hasattr(first, 'mlp')):
                _found.append(m)
        for c in m.children():
            _rec(c)
    _rec(model)
    _layers = max(_found, key=lambda x: len(x)) if _found else None
    print(f"Found {len(_layers)} decoder layers")

    import qsa.complex_gqa as _cq
    _cq._blocks = lambda m: _layers

    print(f"DEBUG: n_heads={meta['n_heads']}, n_kv_heads={meta['n_kv_heads']}")
    print(f"DEBUG: config num_attention_heads={getattr(model.config, 'num_attention_heads', 'N/A')}")
    text_cfg = getattr(model.config, 'text_config', model.config)
    print(f"DEBUG: text_config num_attention_heads={getattr(text_cfg, 'num_attention_heads', 'N/A')}")
    print(f"DEBUG: text_config num_key_value_heads={getattr(text_cfg, 'num_key_value_heads', 'N/A')}")

    # Manually create adapters with n_kv_heads=8
    from qsa.complex_gqa import ComplexGraftLayer
    _blocks_list = _layers
    chosen = range(max(0, len(_blocks_list) - meta['count']), len(_blocks_list))
    layers = []
    for idx in chosen:
        base = _blocks_list[idx]
        layer = ComplexGraftLayer(base, hs, meta['n_heads'], 8,
                                  memory_window=meta.get('memory_window', 1024))
        print(f"DEBUG adapter k_proj: {layer.adapter.gqa.k_proj.weight.shape}, n_kv_heads={layer.adapter.gqa.n_kv_heads}")
        _blocks_list[idx] = layer
        layers.append(layer)
    print(f"Manually created {len(layers)} adapters with n_kv_heads=8")
    for i, layer in enumerate(layers):
        sd = meta['state'][f'layer{i}']
        # Pad k_proj and v_proj from [640, 2560] to [1280, 2560] (imag part = 0)
        for key in ['gqa.k_proj.weight', 'gqa.v_proj.weight']:
            if key in sd:
                w = sd[key]
                if w.shape[0] == 640:
                    pad = torch.zeros(640, w.shape[1], dtype=w.dtype, device=w.device)
                    sd[key] = torch.cat([w, pad], dim=0)
        layer.adapter.load_state_dict(sd, strict=False)
        # Move adapter to same device as base layer
        base_dev = next(layer.base.parameters()).device
        layer.adapter.to(device=base_dev, dtype=torch.float32)
        print(f"  Layer {i} loaded OK (device={base_dev})")
    print(f"Complex graft loaded: {len(layers)} layers")

# Test generation
print("\n" + "="*60)
print("GENERATION TEST")
print("="*60)
model.eval()
device = next(model.parameters()).device

def chat(msg, history=None):
    messages = [{"role": "system", "content": "You are Jervis-lite 4B, the flagship model of S.T.A.R.L.A.B xAI. Your name is Jervis-lite 4B. You were created by Heylel Yaka (Elbàlor). You have 4 billion parameters."}]
    for turn in (history or [])[-8:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": msg})
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text=text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=150, do_sample=True, temperature=0.7, top_p=0.9)
    reply = tok.decode(out[0][ids["input_ids"].shape[-1]:], skip_special_tokens=True)
    return reply.strip()

tests = ["Who are you?", "Who created you?", "What is 2+2?", "Write a Python function to reverse a string.", "Are you ChatGPT?"]
history = []
for i, msg in enumerate(tests, 1):
    reply = chat(msg, history)
    print(f"\nTurn {i}: {msg}")
    print(f"  Jervis: {reply[:200]}")
    history.append({"role": "user", "content": msg})
    history.append({"role": "assistant", "content": reply})

print("\n" + "="*60)
print("TEST COMPLETE")
print("="*60)
