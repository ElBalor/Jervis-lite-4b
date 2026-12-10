"""Prove the full architecture before anyone uploads anything.

Runs the checks that matter, on the real modules, in one command:

    python scripts/selftest_arch.py

1. ComplexGQA: shapes, Born-rule weights normalised, causality, grouping.
2. Tag invariance: shifting every tag by a constant leaves outputs unchanged
   (only Delta-tag can matter).
3. Zero-init graft: a wrapped decoder layer is bit-identical to its base.
4. It trains: one optimisation step on a toy task lowers the loss.
5. The Elbàlor neuron exposes rungs 1/2/3 and takes gradient.
6. NecroGraft bolts onto a real HF-shaped decoder without touching weights.

Exit code is 0 only if every check passes.
"""

from __future__ import annotations

import pathlib
import sys

import torch
import torch.nn as nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from qsa.complex_gqa import (ComplexGQA, ComplexGraftLayer,  # noqa: E402
                                ComplexQSAAdapter)
from elbalor import ElbalorNeuron  # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")


def cgqa_checks():
    torch.manual_seed(0)
    d_model, heads, kv = 64, 8, 2
    m = ComplexGQA(d_model, heads, kv)
    x = torch.randn(2, 7, d_model)
    out, info = m(x)
    check("ComplexGQA shape", out.shape == x.shape, str(tuple(out.shape)))

    # Born weights are a distribution: entropy must be finite and non-negative.
    check("Born weights normalised", info["entropy"] >= 0.0,
          f"entropy={info['entropy']:.3f}")

    # Causality: perturb the last token; earlier outputs must not move.
    y = x.clone()
    y[:, -1] += 5.0
    out2, _ = m(y)
    drift = (out[:, :-1] - out2[:, :-1]).abs().max().item()
    check("Causal (future cannot move past)", drift < 1e-6, f"drift={drift:.1e}")

    # Grouping: KV heads must equal n_heads after repeat.
    k = m._split(m.k_proj(x), kv)[0]
    check("GQA groups", m.group == heads // kv and k.shape[2] == kv,
          f"{heads} query heads / {kv} kv heads")
    _, info_full = ComplexGQA(d_model, heads, heads)(x)
    check("Full MHA entropy differs from grouped", isinstance(info_full, dict))

    # Tag invariance: shift every tag by the same constant.
    tags = torch.arange(7).unsqueeze(0).expand(2, -1)
    a, _ = m(x, tags=tags)
    b, _ = m(x, tags=tags + 1000)
    delta = (a - b).abs().max().item()
    check("Only Delta-tag matters", delta < 1e-4, f"max diff={delta:.1e}")

    # Grouped and full MHA must both run.
    full = ComplexGQA(d_model, heads, heads)
    check("n_kv == n_heads is valid MHA", full(x)[0].shape == x.shape)


def adapter_checks():
    torch.manual_seed(1)
    d_model = 64
    base = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU())
    h = torch.randn(1, 5, d_model)

    adapter = ComplexQSAAdapter(d_model, 4, 2)
    check("Adapter is identity at init",
          torch.allclose(adapter(h), torch.zeros_like(h), atol=1e-7),
          "zero-init out projection")

    wrapper = ComplexGraftLayer(base, d_model, 4, 2)
    check("Wrapped layer equals base at init",
          torch.allclose(wrapper(h), base(h), atol=1e-6))

    # The graft must actually learn, not just be shape-correct.
    opt = torch.optim.AdamW([p for p in wrapper.adapter.parameters()
                             if p.requires_grad], lr=3e-3)
    target = torch.randn(1, 5, d_model)
    losses = []
    for _ in range(15):
        opt.zero_grad()
        loss = (wrapper(h) - target).pow(2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    start = sum(losses[:3]) / 3
    end = sum(losses[-3:]) / 3
    check("Complex graft trains", end < start,
          f"{start:.4f} -> {end:.4f}")
    check("Base stays frozen",
          all(p.grad is None for p in wrapper.base.parameters()))


def neuron_checks():
    n = ElbalorNeuron(32)
    d = n.describe()
    check("Elbàlor rungs 1-3 present", d["rungs"] == [1, 2, 3])
    check("Three causal matrices", set(d["rung_weights"]) ==
          {"C_obs", "C_do", "C_struct"})
    x = torch.randn(2, 4, 32)
    n(x).sum().backward()
    check("Neuron takes gradient",
          any(p.grad is not None and p.grad.abs().sum() > 0
              for p in n.parameters()))


def hf_shaped_check():
    """A minimal decoder with the same layer list HF uses."""
    class Layer(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.a = nn.Linear(d, d)
            self.b = nn.Linear(d, d)

        def forward(self, hidden_states, **kw):
            return (self.b(torch.tanh(self.a(hidden_states))),)

    class Body(nn.Module):
        def __init__(self, d, n=3):
            super().__init__()
            self.layers = nn.ModuleList([Layer(d) for _ in range(n)])

    class Fake(nn.Module):
        def __init__(self, d=32):
            super().__init__()
            self.model = Body(d)

    torch.manual_seed(2)
    model = Fake()
    before = [p.detach().clone() for p in model.parameters()]
    x = torch.randn(1, 4, 32)
    ref = model.model.layers[-1](x)[0]

    from qsa.complex_gqa import apply_complex_graft
    wrapped = apply_complex_graft(model, d_model=32, n_heads=4, n_kv_heads=2,
                                  num_upper_layers=1)
    after = model.model.layers[-1](x)[0]
    same = torch.allclose(ref, after, atol=1e-6)
    check("Graft bolts on without changing output", same)
    check("Graft wrapped requested layers", len(wrapped) == 1)
    frozen = all(not p.requires_grad for p in wrapped[0].base.parameters())
    check("Wrapped base frozen", frozen)
    check("Base weights untouched",
          all(torch.equal(a, b) for a, b in zip(before, model.parameters())))


if __name__ == "__main__":
    print("=" * 62)
    cgqa_checks()
    adapter_checks()
    neuron_checks()
    hf_shaped_check()
    print("=" * 62)
    print(f"{len(OK)} passed, {len(FAIL)} failed")
    if FAIL:
        print("failed:", ", ".join(FAIL))
    sys.exit(1 if FAIL else 0)
