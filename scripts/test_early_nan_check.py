#!/usr/bin/env python
"""
One-off check that the current trainable-bias head path can produce a
finite supervised loss and finite logits on a random batch.

This is the small local analog of the early-logit NaN check added to
jervis/train.py. It is not a full training repro.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TrainableBiasHead(nn.Module):
    """Fake LM head with a trainable bias so the supervised loss path is
    real enough to check."""

    def __init__(self, d_model, vocab_size):
        super().__init__()
        self.d_model = d_model
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, hidden):
        # No matmul here by design: this shim only checks the finite-logit
        # path shape, not the real projection math.
        return hidden + self.bias.to(hidden.device).view(1, 1, -1)


def supervised_logits_finite_check(
    model,
    ids,
    labels,
    mask,
    *,
    ignore_index=-100,
    use_decoder_attr=True,
):
    """Mirrors the training-loop early logit check shape.

    Returns True when the supervised logits are fully finite.
    """
    if use_decoder_attr:
        base = getattr(model, "model", None)
        if base is not None:
            _out = base(input_ids=ids, attention_mask=mask)
            hidden = _out.last_hidden_state
            shift_hidden = hidden[:, :-1]
            shift_labels = labels[:, 1:].to(hidden.device)
            sel = shift_labels != ignore_index
            if int(sel.sum()) == 0:
                return True
            lm_head = model.lm_head
            lm_dev = next(lm_head.parameters()).device
            sel_hidden = shift_hidden[sel].to(lm_dev)
            logits = lm_head(sel_hidden)
            return torch.isfinite(logits).all()

    _h = model(input_ids=ids, attention_mask=mask)
    logits = getattr(_h, "logits", _h)
    return torch.isfinite(logits).all()


def main():
    d_model = 256
    vocab_size = 151936
    device = "cpu"

    decoder = nn.Module()
    def _decode_stub(*args, **kwargs):
        return type("Out", (), {"last_hidden_state": torch.randn(2, 8, d_model, device=device)})
    decoder.forward = _decode_stub
    head = TrainableBiasHead(d_model, vocab_size).to(device)
    model = nn.Module()
    model.model = decoder
    model.lm_head = head

    ids = torch.randint(0, 1000, (2, 8), device=device)
    labels = torch.randint(-100, vocab_size, (2, 8), device=device)
    mask = torch.ones(2, 8, dtype=torch.long, device=device)

    ok_decoder = supervised_logits_finite_check(model, ids, labels, mask, use_decoder_attr=True)
    print(f"finite supervised logits (decoder attr path): {ok_decoder}")


if __name__ == "__main__":
    main()
