"""Print the bad-batch snapshot written by jervis/train.py.

Run this in a Kaggle cell after you stop the run (or after training ends)
when `/kaggle/working/dataset/jervis-run/diag/bad_batch.pt` exists.

It shows the exact tensors from the first non-finite batch:
- epoch, batch, loss value, lr,
- supervised logits (first 32 supervised positions),
- supervised hidden slice (first 32 positions),
- Born correction (if the born head is on),
- grad norm before clipping,
- top parameter grad norms.
"""
import pathlib
import sys

import torch

SNAP = pathlib.Path("/kaggle/working/dataset/jervis-run/diag/bad_batch.pt")


def _tensor_report(label, t):
    if t is None:
        print(f"  {label}: n/a")
        return
    if not isinstance(t, torch.Tensor):
        print(f"  {label}: not a tensor ({type(t).__name__})")
        return
    t = t.detach() if hasattr(t, "detach") else t
    finite = bool(torch.isfinite(t).all().item())
    print(f"  {label}:")
    print(f"    shape={tuple(t.shape)} dtype={t.dtype} finite={finite}")
    if t.is_complex():
        r = torch.view_as_real(t)
        ar = r.norm(dim=-1)
        fin_ar = bool(torch.isfinite(ar).all().item())
        print(f"    finite(abs)={fin_ar}")
        print(f"    absmean={float(ar.mean()):.6e} "
              f"absmin={float(ar.min()):.6e} absmax={float(ar.max()):.6e}")
        if not fin_ar:
            bad = (~torch.isfinite(ar)).nonzero(as_tuple=False)
            print(f"    bad abs positions (first 50): {bad[:50].tolist()}")
    else:
        print(f"    min={float(t.min()):.6e} max={float(t.max()):.6e}")
        print(f"    mean={float(t.mean()):.6e} "
              f"absmean={float(t.abs().mean()):.6e}")
        if not finite:
            bad = (~torch.isfinite(t)).nonzero(as_tuple=False)
            print(f"    non-finite positions (first 50): {bad[:50].tolist()}")
            print(f"    count non-finite: {int(bad.shape[0])} of {t.numel()}")


def main():
    if not SNAP.exists():
        print(f"[diag] no {SNAP}")
        sys.exit(0)

    try:
        data = torch.load(SNAP, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001
        print(f"[diag] failed to load {SNAP}: {type(exc).__name__}: {exc}")
        sys.exit(1)

    print("=" * 80)
    print("[diag] bad-batch snapshot")
    print("=" * 80)

    for key in ("note", "epoch", "batch_idx", "batch_in_perm",
                "loss_scalar", "lr", "supervised_positions",
                "supervised_logits_shape_full",
                "supervised_hidden_shape_full"):
        if key in data:
            print(f"  {key}: {data[key]}")

    for key in ("ids", "labels", "mask"):
        t = data.get(key)
        if isinstance(t, torch.Tensor):
            vals = t.detach().cpu().reshape(-1).tolist()
            print(f"  {key}: shape={tuple(t.shape)} values={vals[:80]}")
            if len(vals) > 80:
                print(f"    ... ({len(vals)} total)")
        elif key in data:
            print(f"  {key}: {t}")

    trace = data.get("nan_trace")
    if trace:
        print("-" * 80)
        print("nan trace (first non-finite modules):")
        for r in trace:
            if "error" in r:
                print(f"  error: {r['error']}")
                continue
            print(f"  module: {r.get('module')}  type: {r.get('module_type')}")
            print(f"    shape={r.get('shape')} dtype={r.get('dtype')} "
                  f"nonfinite={r.get('nonfinite')}/{r.get('numel')} "
                  f"input_nonfinite={r.get('input_nonfinite')}")
    elif "nan_trace" in data:
        print("  nan_trace: empty (the replay finished with finite outputs)")

    if data.get("grad_norm_inf") is not None:
        print("-" * 80)
        print(f"  grad_norm_inf: {data['grad_norm_inf']}")

    tops = data.get("top_param_grad_norms") or []
    if tops:
        print("-" * 80)
        print("top parameter gradient norms:")
        for name, norm in tops[:24]:
            print(f"  {name:<70s} {norm:.6e}")

    print("-" * 80)
    print("supervised loss path:")
    _tensor_report("supervised_logits", data.get("supervised_logits"))
    _tensor_report("supervised_hidden", data.get("supervised_hidden"))
    _tensor_report("born_correction", data.get("born_correction"))

    print("=" * 80)
    print("[diag] snapshot read complete")

    # Optional second file: bad_param.pt is written when a parameter itself
    # goes NaN/Inf right after an optimizer step.
    param_snap = SNAP.parent / "bad_param.pt"
    if param_snap.exists():
        try:
            pdata = torch.load(param_snap, map_location="cpu",
                               weights_only=False)
        except Exception as exc:  # noqa: BLE001
            print(f"[diag] failed to load {param_snap}: "
                  f"{type(exc).__name__}: {exc}")
            return
        print("=" * 80)
        print("[diag] bad-param snapshot")
        print("=" * 80)
        for key in ("epoch", "batch_idx", "batch_in_perm", "lr",
                    "gnorm_before_step"):
            if key in pdata:
                print(f"  {key}: {pdata[key]}")
        for entry in pdata.get("bad_params", []):
            print("-" * 80)
            print(f"  name: {entry.get('name')}")
            print(f"  shape: {entry.get('shape')}  dtype: {entry.get('dtype')}")
            print(f"  non_finite: {entry.get('non_finite')} / "
                  f"{entry.get('numel')}")
            print(f"  absmax_finite: {entry.get('absmax_finite')}")
            print(f"  grad_norm: {entry.get('grad_norm')}")
            print(f"  first_bad: {entry.get('first_bad')}")
        print("=" * 80)
        print("[diag] bad-param snapshot read complete")


if __name__ == "__main__":
    main()
