"""One-shot patch for an already-installed elbalor (Kaggle, no network).

Run this in a notebook cell before training:

    !python /kaggle/working/Jervis-lite-4b/kaggle/patch_elbalor.py

It makes ArchD safe under half precision (fp16/bf16) by:
  * casting the complex core input to float32 complex (never complex half),
  * keeping C_proj_in / C_proj_out / heads in float32,
  * keeping ALL state buffers (thermal_mag, C_real, C_do_*, etc.) in float32,
  * dropping the host-dtype cast in the graft helper.
Idempotent: safe to run more than once.
"""
from __future__ import annotations

import pathlib
import re

_ROBUST_Z = "z = (torch.complex(x.real.float(), x.imag.float()) if x.is_complex() else torch.complex(x.float(), torch.zeros_like(x, dtype=torch.float32))) @ self.weight.to(torch.complex64).t() + self.bias.to(torch.complex64)"
_ROBUST_ZDO = "z_do = (torch.complex(x_do.real.float(), x_do.imag.float()) if x_do.is_complex() else torch.complex(x_do.float(), torch.zeros_like(x_do, dtype=torch.float32))) @ self.weight.to(torch.complex64).t() + self.bias.to(torch.complex64)"

try:
    import elbalor.architecture_d as _ad
    _ad_path = pathlib.Path(_ad.__file__)
except Exception as exc:  # noqa: BLE001
    raise SystemExit(f"elbalor not installed: {exc}")

_ad_src = _ad_path.read_text(encoding="utf-8")
for _old in ("z = x @ self.weight.t() + self.bias",
             "z = x.to(self.weight.dtype) @ self.weight.t() + self.bias",
             "z = x @ self.weight.t().to(x.dtype) + self.bias.to(x.dtype)"):
    if _old in _ad_src:
        _ad_src = _ad_src.replace(_old, _ROBUST_Z)
for _old in ("z_do = x_do @ self.weight.t() + self.bias",
             "z_do = x_do.to(self.weight.dtype) @ self.weight.t() + self.bias"):
    if _old in _ad_src:
        _ad_src = _ad_src.replace(_old, _ROBUST_ZDO)

_ENHANCED_APPLY = (
    "    def _apply(self, fn, recurse=True):\n"
    "        out = super()._apply(fn, recurse)\n"
    "        # Keep C_proj linears AND all state buffers in float32: host dtype\n"
    "        # (half) would break precision and cause NaN.\n"
    "        for _m in (getattr(self, \"C_proj_in\", None),\n"
    "                    getattr(self, \"C_proj_out\", None)):\n"
    "            if _m is not None:\n"
    "                _m.to(torch.float32)\n"
    "        for _name, _buf in list(self._buffers.items()):\n"
    "            if torch.is_floating_point(_buf):\n"
    "                self._buffers[_name] = _buf.to(torch.float32)\n"
    "        return out\n"
)
# Remove any existing _apply method, then insert the enhanced one.
_ad_src = re.sub(r"    def _apply\(self, fn, recurse=True\):\n(?:        .*\n)*?        return out\n", "", _ad_src, count=1)
anchor = "        self._pending_mag = None\n"
assert anchor in _ad_src, "anchor not found in architecture_d.py"
_ad_src = _ad_src.replace(anchor, anchor + "\n" + _ENHANCED_APPLY, 1)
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
# Ensure ArchD_MLP._apply pins heads AND buffers (float32).
_em_src = re.sub(r"    def _apply\(self, fn, recurse=True\):\n(?:        .*\n)*?        return out\n", "", _em_src, count=1)
anchor = "class ArchD_MLP(nn.Module):\n"
assert anchor in _em_src
_method = ("class ArchD_MLP(nn.Module):\n"
           "    def _apply(self, fn, recurse=True):\n"
           "        out = super()._apply(fn, recurse)\n"
           "        for _h in getattr(self, \"heads\", []):\n"
           "            _h.to(torch.float32)\n"
           "        for _name, _buf in list(self._buffers.items()):\n"
           "            if torch.is_floating_point(_buf):\n"
           "                self._buffers[_name] = _buf.to(torch.float32)\n"
           "        return out\n\n")
_em_src = _em_src.replace(anchor, _method, 1)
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
