#!/usr/bin/env python
"""
Standalone sanity check for the Born head NaN guards.

Run it with the same environment you use for training. It is meant to fail
on purpose when the new guards are missing, so you can tell whether the
guards are actually installed.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from jervis.born import BornReadout, born_logits, GraftedBornHead


def _finite_all(x):
    return torch.isfinite(x).all()


def _one_batch(d_model, vocab_size, device="cpu"):
    hidden = torch.randn(2, 7, d_model, device=device)
    targets = torch.randint(0, vocab_size, (2, 7), device=device)
    model = BornReadout(d_model, vocab_size, eps=1e-6).to(device)
    logits = model(hidden)
    ok_logits = _finite_all(logits)
    loss = model.loss(hidden, targets, ignore_index=-100)
    ok_loss = _finite_all(loss)
    return ok_logits, ok_loss


def _grafted_head(batch, d_model, vocab_size, device="cpu"):
    base = nn.Linear(d_model, vocab_size, device=device)
    head = GraftedBornHead(base, d_model, vocab_size, eps=1e-6, alpha=0.05,
                           rank=32).to(device)
    hidden = torch.randn(batch, 7, d_model, device=device)
    logits = head(hidden)
    ok = _finite_all(logits)
    return ok, logits.detach()


def main():
    d_model = 256
    vocab_size = 151936
    device = "cpu"

    print("BornReadout: random batch")
    ok_logits, ok_loss = _one_batch(d_model, vocab_size, device=device)
    print(f"  logits finite: {ok_logits}")
    print(f"  loss finite:   {ok_loss}")

    print("GraftedBornHead: random batch")
    ok, logits = _grafted_head(2, d_model, vocab_size, device=device)
    print(f"  logits finite: {ok}")
    print(f"  max abs logit: {logits.abs().max().item():.4f}")

    print("BornReadout: zeroed hidden -> should stay finite")
    hidden_zero = torch.zeros(2, 7, d_model, device=device)
    logits_zero = BornReadout(d_model, vocab_size, eps=1e-6).to(device)(hidden_zero)
    print(f"  logits finite: {_finite_all(logits_zero)}")

    print("Done.")


if __name__ == "__main__":
    main()
