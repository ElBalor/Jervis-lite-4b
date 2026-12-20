"""Optimizers for Jervis training.

bitsandbytes 8-bit optimizers reject complex64 gradients, so the QSA complex
graft (ArchD + neuron cores) uses this plain AdamW variant. It keeps the two
moment states and a full-precision master copy on CPU. Only the parameter and
its gradient stay on the GPU.

Why CPU states: 16 bytes per complex64 parameter on the GPU (exp_avg and
exp_avg_sq are both complex64) is ~1.3 GB for the 4B run's 24 complex params.
On a 14.56 GiB T4 that is the difference between fitting and OOM at the first
optimizer step. The CPU update is exact AdamW, so the math does not change.
"""

from __future__ import annotations

import math

import torch
from torch.optim import Optimizer


class CPUOffloadAdamW(Optimizer):
    """AdamW whose exp_avg / exp_avg_sq / master weight live on CPU.

    Matches ``torch.optim.AdamW(..., weight_decay=0, foreach=False)`` for
    real and complex parameters. On each step the gradient is copied to CPU,
    the update runs there, and the parameter is copied back to its device.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0):
        if lr < 0.0:
            raise ValueError(f"invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"invalid betas: {betas}")
        if eps < 0.0:
            raise ValueError(f"invalid eps: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"invalid weight_decay: {weight_decay}")
        defaults = {"lr": lr, "betas": betas, "eps": eps,
                    "weight_decay": weight_decay}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.detach()
                if grad.is_sparse:
                    raise RuntimeError("CPUOffloadAdamW does not support sparse grads")

                state = self.state[p]
                if not state:
                    # Keep the master in the widest dtype the parameter uses,
                    # so complex64 stays complex64 and fp32 stays fp32.
                    if p.is_complex():
                        master_dtype = (torch.complex128 if p.dtype == torch.complex128
                                        else torch.complex64)
                    else:
                        master_dtype = (torch.float64 if p.dtype == torch.float64
                                        else torch.float32)
                    state["step"] = 0
                    state["master"] = p.detach().to("cpu", master_dtype).clone()
                    state["exp_avg"] = torch.zeros_like(state["master"])
                    state["exp_avg_sq"] = torch.zeros_like(state["master"])

                master = state["master"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                g = grad.to("cpu", master.dtype)
                state["step"] += 1
                t = state["step"]

                # torch.optim.AdamW views complex tensors as real (view_as_real)
                # and runs the update on real and imaginary parts separately.
                # Do the same so the result matches torch AdamW exactly.
                def _real(t_):
                    return torch.view_as_real(t_) if t_.is_complex() else t_

                m_r, g_r = _real(master), _real(g)
                ea_r, eas_r = _real(exp_avg), _real(exp_avg_sq)

                ea_r.mul_(beta1).add_(g_r, alpha=1.0 - beta1)
                eas_r.mul_(beta2).addcmul_(g_r, g_r, value=1.0 - beta2)

                bias_correction1 = 1.0 - beta1 ** t
                bias_correction2 = 1.0 - beta2 ** t
                step_size = lr / bias_correction1
                denom_r = (eas_r.sqrt() / math.sqrt(bias_correction2)).add_(eps)

                if weight_decay != 0.0:
                    m_r.mul_(1.0 - lr * weight_decay)
                m_r.addcdiv_(ea_r, denom_r, value=-step_size)

                p.copy_(master.to(device=p.device, dtype=p.dtype))

        return loss
