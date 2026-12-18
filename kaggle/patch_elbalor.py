"""One-shot patch for an already-installed elbalor (Kaggle, no network).

Run this in a notebook cell before training:

    !python /kaggle/working/Jervis-lite-4b/kaggle/patch_elbalor.py

It makes ArchD safe under half precision (fp16/bf16) by:
  * casting the complex core input to float32 complex (never complex half),
  * keeping C_proj_in / C_proj_out / heads in float32,
  * dropping the host-dtype cast in the graft helper.
Idempotent: safe to run more than once.
"""
from __future__ import annotations

import pathlib

_ROBUST_Z = (
    "        if x.is_complex():\n"
    "            x = torch.complex(x.real.float(), x.imag.float())\n"
    "        else:\n"
    "            x = torch.complex(x.float(),\n"
    "                              torch.zeros_like(x, dtype=torch.float32))\n"
    "        z = x @ self.weight.to(torch.complex64).t() + self.bias.to(torch.complex64)"
)
_ROBUST_ZDO = (
    "                    if x_do.is_complex():\n"
    "                        x_do = torch.complex(x_do.real.float(), x_do.imag.float())\n"
    "                    else:\n"
    "                        x_do = torch.complex(x_do.float(),\n"
    "                                            torch.zeros_like(x_do, dtype=torch.float32))\n"
    "                    z_do = x_do @ self.weight.to(torch.complex64).t() + self.bias.to(torch.complex64)"
)

try:
    import elbalor.architecture_d as _ad
    _ad_path = pathlib.Path(_ad.__file__)
except Exception as exc:  # noqa: BLE001
    raise SystemExit(f"elbalor not installed: {exc}")

_ad_src = _ad_path.read_text(encoding="utf-8")
# Collapse any prior variant to the robust form.
for _old in ("z = x @ self.weight.t() + self.bias",
             "z = x.to(self.weight.dtype) @ self.weight.t() + self.bias",
             "z = x @ self.weight.t().to(x.dtype) + self.bias.to(x.dtype)"):
    if _old in _ad_src:
        _ad_src = _ad_src.replace(_old, _ROBUST_Z)
for _old in ("                    z_do = x_do @ self.weight.t() + self.bias",
             "                    z_do = x_do.to(self.weight.dtype) @ self.weight.t() + self.bias"):
    if _old in _ad_src:
        _ad_src = _ad_src.replace(_old, _ROBUST_ZDO)
# _apply override (pin C_proj linears to float32)
if "def _apply(self, fn, recurse=True):" not in _ad_src:
    anchor = "        self._pending_mag = None\n"
    method = (anchor +
              "\n    def _apply(self, fn, recurse=True):\n"
              "        out = super()._apply(fn, recurse)\n"
              "        for _m in (getattr(self, \"C_proj_in\", None),\n"
              "                    getattr(self, \"C_proj_out\", None)):\n"
              "            if _m is not None:\n"
              "                _m.to(torch.float32)\n"
              "        return out\n")
    assert anchor in _ad_src, "anchor not found in architecture_d.py"
    _ad_src = _ad_src.replace(anchor, method, 1)
_ad_path.write_text(_ad_src, encoding="utf-8")
print("patched", _ad_path)

try:
    import elbalor.model as _em
    _em_path = pathlib.Path(_em.__file__)
except Exception as exc:  # noqa: BLE001
    raise SystemExit(f"elbalor not installed: {exc}")

_em_src = _em_path.read_text(encoding="utf-8")
_old = "    def forward(self, x, task_idx=0):\n        x = torch.complex(x, torch.zeros_like(x))\n"
_new = ("    def forward(self, x, task_idx=0):\n"
        "        in_dtype = x.dtype\n"
        "        x = torch.complex(x.float(), torch.zeros_like(x, dtype=torch.float32))\n")
if _old in _em_src:
    _em_src = _em_src.replace(_old, _new)
_old2 = ("        if self.task_bias_mode == \"fixed\":\n"
         "            return self.heads[task_idx](h)\n"
         "        return self.heads[0](h)")
_new2 = ("        if self.task_bias_mode == \"fixed\":\n"
         "            return self.heads[task_idx](h).to(in_dtype)\n"
         "        return self.heads[0](h).to(in_dtype)")
if _old2 in _em_src:
    _em_src = _em_src.replace(_old2, _new2)
# _apply override for heads
if "def _apply(self, fn, recurse=True):" not in _em_src:
    anchor = "class ArchD_MLP(nn.Module):\n    def __init__"
    method = ("class ArchD_MLP(nn.Module):\n"
             "    def _apply(self, fn, recurse=True):\n"
             "        out = super()._apply(fn, recurse)\n"
             "        for _h in getattr(self, \"heads\", []):\n"
             "            _h.to(torch.float32)\n"
             "        return out\n\n"
             "    def __init__")
    assert anchor in _em_src, "anchor not found in model.py"
    _em_src = _em_src.replace(anchor, method, 1)
_em_path.write_text(_em_src, encoding="utf-8")
print("patched", _em_path)

try:
    import elbalor.graft as _gf
    _gf_path = pathlib.Path(_gf.__file__)
except Exception as exc:  # noqa: BLE001
    raise SystemExit(f"elbalor not installed: {exc}")

_gf_src = _gf_path.read_text(encoding="utf-8")
_old = ("        if anchor is not None:\n"
        "            branch.to(device=anchor.device)\n"
        "            if anchor.is_floating_point():\n"
        "                branch.to(dtype=anchor.dtype)\n")
_new = ("        if anchor is not None:\n"
        "            branch.to(device=anchor.device)\n")
if _old in _gf_src:
    _gf_src = _gf_src.replace(_old, _new)
_gf_path.write_text(_gf_src, encoding="utf-8")
print("patched", _gf_path)

print("DONE")
