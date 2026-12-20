"""The Born readout head: logits come from magnitude squared, not a dot product.

QSA already reads probabilities as ``|<q|k>|^2``. The language head should obey
the same rule, or the model believes one thing about attention and another
about its own vocabulary:

    psi_j  = r_j + i * i_j
    p_j    ∝ |psi_j|^2 = r_j^2 + i_j^2
    logit_j = log(r_j^2 + i_j^2 + eps)

That is what ``BornReadout`` trains: one complex projection to the vocabulary,
then a log of the squared magnitude. Softmax over those logits is exactly the
normalised Born distribution, so nothing downstream changes — cross-entropy
still works, and the head now shares the geometry of the attention that feeds
it.

``eps`` matters: a vocabulary entry whose amplitude collapses to zero would
otherwise be ``log(0) = -inf`` and kill the whole row with NaN.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["BornReadout", "GraftedBornHead", "born_logits",
           "born_probabilities", "unwrap_born_head"]


def born_logits(r, i, eps=1e-6):
    """``log(r^2 + i^2 + eps)`` — the log-probability shape of a Born readout."""
    r = r.float()
    i = i.float()
    return torch.log(r * r + i * i + eps)


def born_probabilities(r, i, eps=1e-6, dim=-1):
    """Normalised Born distribution over the last dimension."""
    power = r * r + i * i + eps
    return power / power.sum(dim=dim, keepdim=True)


class GraftedBornHead(nn.Module):
    """Born readout grafted onto a frozen, pretrained LM head.

    The base head is the Qwen head and it never moves. The graft adds a complex
    projection to the vocabulary and a **vocabulary-centred** log-magnitude
    correction:

        logits = base(h) + alpha * (log|psi|^2 - mean_v log|psi|^2)

    Centring is what makes the zero-init safe: at step 0 ``proj = 0``, so
    ``log|psi|^2`` is constant over the vocabulary, its mean subtracts it
    exactly, and the model returns the base logits bit for bit — while the
    gradient to ``proj`` is still non-zero because ``alpha`` is 1, not 0.
    A plain zero gate would have frozen the branch instead of starting it.
    """

    def __init__(self, base_head, d_model, vocab_size, eps=1e-6, alpha=0.05,
                 rank=32):
        super().__init__()
        self.base = base_head
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.vocab_size = vocab_size
        self.eps = eps
        # Low-rank pair, LoRA-style: the down projection is random so the up
        # projection gets a real gradient on step one. A single zero weight
        # would sit on the saddle of log(r^2+i^2), whose derivative is zero at
        # the origin — the branch would never move.
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, 2 * vocab_size, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))
        # Built after the model is on the GPU: follow the head it wraps.
        ref = getattr(base_head, "weight", None)
        if ref is not None:
            self.to(device=ref.device, dtype=ref.dtype)

    def _device(self):
        # The device the graft's tensors actually live on. The wrapped base
        # head may be accelerate-dispatched to a different GPU than the
        # hidden state arriving here, so anchor every projection to the base
        # head's own device instead of trusting hidden.device.
        for module in (self.base, self.down, self.up):
            try:
                return next(module.parameters()).device
            except StopIteration:
                continue
        return torch.device("cpu")

    def _psi(self, hidden):
        hidden = hidden.to(self._device())
        # Anchor the amplitude at 1. Two reasons, both load-bearing:
        #   * |psi|^2 = 1 is a constant, so the centred correction is exactly
        #     zero and the base logits are preserved at init;
        #   * the derivative of log|psi|^2 is 2/|psi| at the anchor, so the
        #     branch is alive on step one. At psi = 0 that derivative is zero
        #     and the graft would never move.
        # A real weight can only ever see the real part of a complex hidden
        # state, so applying the same real parameters to the imaginary stream
        # as a complex product, W(x + iy) = Wx + iWy, is what lets the Born
        # branch see both streams while keeping every shape unchanged.
        # With hidden real this collapses to the original computation.
        if hidden.is_complex():
            ar, ai = self.up(self.down(hidden.real)).chunk(2, dim=-1)
            br, bi = self.up(self.down(hidden.imag)).chunk(2, dim=-1)
            r, i = ar - bi, ai + br
        else:
            r, i = self.up(self.down(hidden)).chunk(2, dim=-1)
        return r + 1.0, i

    def forward(self, hidden):
        # The frozen pretrained head is real; only the real part of a complex
        # hidden state can contribute to it. The imaginary stream is carried by
        # the Born branch below, which is where it is meant to act.
        hidden = hidden.to(self._device())
        base = self.base(hidden.real) if hidden.is_complex() else self.base(hidden)
        r, i = self._psi(hidden)
        z = born_logits(r, i, self.eps)
        z = z - z.mean(dim=-1, keepdim=True)
        # Centre to zero mean, then bound the scale. Without this a single
        # ordinary step moves the correction to ~30% of the base logit vector
        # and the first epoch diverges (measured: eval loss 2.75 -> 5.50).
        # The denominator is floored at 1, so at init (z == 0) the branch is
        # exactly identity *and* its gradient stays finite -- dividing by a
        # tiny std would instead blow the gradient up on step one.
        z = z / (z.abs().mean(dim=-1, keepdim=True) + 1.0)
        # Hard bound on the correction so one bad step cannot push it to an
        # arbitrarily large fraction of the base logits. The denominator floor
        # already keeps the gradient finite at init; this adds a ceiling when
        # the correction itself turns non-finite or grows out of range.
        z = torch.clamp(z, min=-1.0, max=1.0)
        return (base + self.alpha * z).to(base.dtype)

    def born_probabilities(self, hidden):
        hidden = hidden.to(self._device())
        r, i = self._psi(hidden)
        return born_probabilities(r, i, self.eps)


def unwrap_born_head(model):
    """Restore the plain pretrained head so the folder loads anywhere."""
    head = getattr(model, "lm_head", None)
    if isinstance(head, GraftedBornHead):
        model.lm_head = head.base
        return True
    return False


class BornReadout(nn.Module):
    """Vocabulary head on the complex plane.

    Args:
        d_model: hidden width.
        vocab_size: number of tokens (Qwen's tokenizer size).
        eps: floor inside the log so a dead amplitude cannot produce -inf.
    """

    def __init__(self, d_model, vocab_size, eps=1e-6, bias=True):
        super().__init__()
        self.vocab_size = vocab_size
        self.eps = eps
        # One real projection to 2*vocab: the first half is the real part of
        # psi, the second half the imaginary part.
        self.proj = nn.Linear(d_model, 2 * vocab_size, bias=bias)

    def forward(self, hidden):
        packed = self.proj(hidden)
        r, i = packed.chunk(2, dim=-1)
        if not torch.isfinite(r).all() or not torch.isfinite(i).all():
            r = torch.where(torch.isfinite(r), r, torch.zeros_like(r))
            i = torch.where(torch.isfinite(i), i, torch.zeros_like(i))
        return born_logits(r, i, self.eps)

    def probabilities(self, hidden):
        packed = self.proj(hidden)
        r, i = packed.chunk(2, dim=-1)
        return born_probabilities(r, i, self.eps)

    def loss(self, hidden, targets, ignore_index=-100):
        return F.cross_entropy(
            self.forward(hidden).reshape(-1, self.vocab_size),
            targets.reshape(-1), ignore_index=ignore_index)
