"""Replay jervis/train.py's graft stack on CPU in bf16 and run one step.

The Colab failure was a device/dtype mismatch inside the graft, so the point of
this script is to build the model exactly the way train.py does (bf16, grafted
after the cast) and prove a forward + backward + optimizer step survives.

CUDA is never touched: torch.cuda.is_available() access-violates on this box.
"""
import torch

torch.manual_seed(0)

from transformers import AutoModelForCausalLM, AutoTokenizer
from necrograft import apply_necrograft, parameter_report
from qsa.complex_gqa import apply_complex_graft

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
dtype = torch.bfloat16

tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=dtype, local_files_only=True).to("cpu")

grafted = apply_necrograft(model, expansion_dim=128, num_upper_layers=6)
print(f"[necrograft] {len(grafted)} modules, "
      f"weight_g device={grafted[0].weight_g.device} "
      f"dtype={grafted[0].weight_g.dtype}")

from jervis.born import GraftedBornHead
model.lm_head = GraftedBornHead(model.lm_head, model.config.hidden_size,
                                model.get_output_embeddings().weight.shape[0])
print(f"[born] up dtype={model.lm_head.up.weight.dtype} "
      f"device={model.lm_head.up.weight.device}")

adapters = apply_complex_graft(model, d_model=model.config.hidden_size,
                               n_heads=model.config.num_attention_heads,
                               n_kv_heads=2, num_upper_layers=4)
print(f"[complex] {len(adapters)} layers")

stats = parameter_report(model)
print(f"[params] trainable {stats['trainable']:,} / {stats['total']:,} "
      f"({stats['fraction']*100:.3f}%)")

params = [p for p in model.parameters() if p.requires_grad]
mix = {(p.device.type, str(p.dtype)) for p in params}
print("[devices] trainable (device, dtype):", sorted(mix))
assert all(d == "cpu" for d, _ in mix), f"a trainable tensor is not on cpu: {mix}"

opt = torch.optim.AdamW(params, lr=5e-4, weight_decay=0.0)
ids = tok("Who are you?", return_tensors="pt")
labels = ids["input_ids"].clone()

model.train()
out = model(input_ids=ids["input_ids"], attention_mask=ids["attention_mask"],
            labels=labels)
loss = out.loss  # new_tensor() would detach the graph
loss.backward()
gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0)
opt.step()
print(f"[step] loss={float(loss):.4f} grad_norm={float(gnorm):.4f}")
assert torch.isfinite(loss), "loss is not finite"
print("OK: grafted 0.5B runs forward+backward+step in bf16 on cpu")

# Windows unloads the CUDA/torchvision DLLs at interpreter shutdown and the
# process dies with 0xC0000005 *after* the work is done (exit 139 from bash).
# Every assertion above has already passed, so leave without teardown: a check
# that reports failure on success is worse than no check.
import os
import sys

sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
