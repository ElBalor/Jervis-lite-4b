"""One-shot patch for qsa (Kaggle, no network): clamp complex attention scores.

Run before training:
    !python /kaggle/working/Jervis-lite-4b/kaggle/patch_qsa.py

The Born readout computes scores = |inner|^2. Under fp16/complex training these
can grow past the softmax safe range and produce inf -> nan. Clamp before the
divide so the forward stays finite. Idempotent.
"""
from __future__ import annotations

import pathlib

try:
    import qsa.complex_gqa as _m
    _path = pathlib.Path(_m.__file__)
except Exception as exc:
    raise SystemExit(f"qsa not installed: {exc}")

src = _path.read_text(encoding="utf-8")
old = ("        scores = inner.real.pow(2) + inner.imag.pow(2)\n"
       "        scores = scores / math.sqrt(self.head_dim)\n")
new = ("        scores = (inner.real.pow(2) + inner.imag.pow(2)).clamp(max=1e4)\n"
       "        scores = scores / math.sqrt(self.head_dim)\n")
if old in src:
    src = src.replace(old, new, 1)
    _path.write_text(src, encoding="utf-8")
    print("patched", _path)
else:
    print("already patched or pattern not found:", _path)
print("DONE")
