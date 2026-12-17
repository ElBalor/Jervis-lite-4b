"""Tests for the Phantom Gate graft: hook attach, drift, grads, save/load.

These run on a tiny randomly initialised Qwen2 config, so no download and no
GPU is needed. A passing test says the graft is wired correctly. It does NOT
say the branch helps a language model -- that needs a real training run.
"""

from __future__ import annotations

import torch

from jervis.phantom_graft import (apply_phantom_gate, load_phantom_gate,
                                 phantom_param_report, reset_phantom_gate,
                                 save_phantom_gate)


def _tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=64)
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


def test_unattached_forward_is_unchanged():
    torch.manual_seed(0)
    model = _tiny_model()
    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        a = model(ids).logits.clone()
    branches = apply_phantom_gate(model, num_upper_layers=0)
    with torch.no_grad():
        b = model(ids).logits.clone()
    assert branches == []
    assert torch.equal(a, b)


def test_drift_at_init_is_small():
    torch.manual_seed(0)
    model = _tiny_model()
    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        base = model(ids).logits.clone()
    apply_phantom_gate(model, num_upper_layers=2, rank=8, high_precision=False)
    with torch.no_grad():
        graft = model(ids).logits.clone()
    drift = (graft - base).abs().max().item()
    assert drift < 1e-2, drift


def test_branch_params_receive_gradient():
    torch.manual_seed(0)
    model = _tiny_model()
    branches = apply_phantom_gate(model, num_upper_layers=2, rank=8,
                                  high_precision=False)
    reset_phantom_gate(branches)
    ids = torch.randint(0, 64, (2, 8))
    out = model(ids, labels=ids)
    out.loss.backward()
    grads = [p.grad for p in branches[0].parameters() if p.grad is not None]
    assert grads, "no gradient reached the Phantom Gate branch"
    assert any(g.abs().sum().item() > 0 for g in grads)


def test_state_reset_keeps_forward_identical():
    torch.manual_seed(0)
    model = _tiny_model()
    branches = apply_phantom_gate(model, num_upper_layers=2, rank=8,
                                  high_precision=False)
    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        reset_phantom_gate(branches)
        a = model(ids).logits.clone()
        reset_phantom_gate(branches)
        b = model(ids).logits.clone()
    assert torch.allclose(a, b, atol=1e-6)


def test_save_load_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = _tiny_model()
    branches = apply_phantom_gate(model, num_upper_layers=2, rank=8,
                                  high_precision=False)
    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        reset_phantom_gate(branches)
        before = model(ids).logits.clone()

    path = save_phantom_gate(branches, tmp_path)
    assert path.endswith("phantom_gate.pt")

    model2 = _tiny_model()
    model2.load_state_dict(model.state_dict())
    loaded = load_phantom_gate(model2, tmp_path)
    assert len(loaded) == 2
    with torch.no_grad():
        reset_phantom_gate(loaded)
        after = model2(ids).logits.clone()
    assert torch.allclose(before, after, atol=1e-6)
    assert "params" in phantom_param_report(loaded)
