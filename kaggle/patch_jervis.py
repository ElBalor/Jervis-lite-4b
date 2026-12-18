"""One-shot patch for an already-checked-out Jervis on Kaggle (no network).

Run this in a notebook cell before training, after patch_elbalor.py:

    !python /kaggle/working/Jervis-lite-4b/kaggle/patch_jervis.py

Fixes the half-precision ArchD crash where the runtime guard referenced a
bare `torch` name that was not in scope (NameError: name 'torch' is not
defined). Idempotent: safe to run more than once.
"""
from __future__ import annotations

import pathlib


def _fix(path: pathlib.Path) -> None:
    src = path.read_text(encoding="utf-8")
    # The runtime guard defined `import torch as _t` but the body used the
    # bare `torch` name, which is not a global in brain.py (and is fragile
    # even where it is). Point the guard at the alias it actually has.
    src = src.replace("                _m.to(torch.float32)\n", "                _m.to(_t.float32)\n")
    src = src.replace("            _h.to(torch.float32)\n", "            _h.to(_t.float32)\n")
    path.write_text(src, encoding="utf-8")
    print("patched", path)


for rel in ("jervis/brain.py", "jervis/train.py"):
    p = pathlib.Path("/kaggle/working/Jervis-lite-4b") / rel
    if not p.exists():
        # fall back to relative to this script's repo root
        p = pathlib.Path(__file__).resolve().parents[1] / rel
    if p.exists():
        _fix(p)
    else:
        print("missing", rel)
print("DONE")