"""Inspect a live 4B run while the GPU is still active.

Drop this into a Kaggle cell after training dies, or after you stop the
training cell. It prints the newest `[nan]` lines from train.log, the last
few logged GPU memory snapshots, and a short snapshot of the bad batches so
you can see whether it is one bad batch that spreads or the whole tail goes
non-finite.

It reads only the log and the saved run artifacts. It does not touch the
model or the GPU training process.
"""
import json
import math
import pathlib
import re
import sys
import torch

RUN_LOG = pathlib.Path("/kaggle/working/dataset/jervis-run/train.log")
RUN_DIR = pathlib.Path("/kaggle/working/dataset/jervis-run")
LAST_PT = RUN_DIR / "last.pt"
BAD_BATCH_PT = RUN_DIR / "diag" / "bad_batch.pt"

NAN_RE = re.compile(
    r"\[\s*nan\]\s+(?:non-finite loss|non-finite logits|non-finite grad norm)"
    r"\s+at\s+batch\s+(\d+)"
)

TS_RE = re.compile(r"^\[(\d+:\d+:\d+)\]")
BATCH_RE = re.compile(
    r"^\s*\[(\d+:\d+:\d+)\]\s+"
    r"epoch\s+(\d+)/\d+\s+batch\s+(\d+)/\d+\s+loss\s+([\d.]+\s*)\s+\([\d.]+\s*s\)\s*$"
)
MEM_RE = re.compile(
    r"\[\s*mem\]\s+live\s+(.*)"
)


def tail(path, n=240):
    if not path.exists():
        return ""
    text = path.read_text(errors="replace")
    lines = text.splitlines()
    return "\n".join(lines[-n:])


def nan_lines(text):
    out = []
    for m in NAN_RE.finditer(text):
        out.append((int(m.group(1)), m.group(0)))
    return out


def newest_nan_region(text, max_lines=260):
    """Return the newest non-finite region, not the oldest one still in the tail.

    Kaggle log tails can hold several non-finite runs from earlier epochs. We
    find every non-finite batch, then pick the highest one and the clean batch
    immediately before it. That is the region that actually matters now.
    """
    lines = text.splitlines()
    last_clean = None
    first_nan_batch = None
    first_nan_ts = None
    last_nan_batch = None
    last_nan_ts = None
    nan_count = 0

    for line in lines:
        m = BATCH_RE.match(line)
        if m:
            ts, epoch, batch, loss_text = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4).strip()
            try:
                float(loss_text)
            except ValueError:
                continue
            if first_nan_batch is None:
                last_clean = (batch, epoch, float(loss_text), ts)
            continue

        nm = NAN_RE.search(line)
        if nm:
            batch = int(nm.group(1))
            if first_nan_batch is None:
                first_nan_batch = batch
                first_nan_ts = _ts_for_line(lines, nm.start())
            last_nan_batch = batch
            last_nan_ts = _ts_for_line(lines, nm.start())
            nan_count += 1

    return {
        "last_clean": last_clean,
        "first_nan_batch": first_nan_batch,
        "first_nan_ts": first_nan_ts,
        "last_nan_batch": last_nan_batch,
        "last_nan_ts": last_nan_ts,
        "nan_count": nan_count,
    }


def _ts_for_line(lines, pos):
    """Best-effort timestamp for a position in the text.

    The nan line itself usually carries no timestamp, so walk backwards to the
    nearest line that starts with a HH:MM:SS stamp.
    """
    line_no = 0
    for i, line in enumerate(lines):
        if len(line) >= max(0, pos):
            line_no = i
            break
    for i in range(line_no, -1, -1):
        m = TS_RE.match(lines[i])
        if m:
            return m.group(1)
    return ""


def batch_summary(text, window=12):
    """Last few clean batch lines before the nan tail, if any.

    Keep this for the simple case where the tail has only one clean tail
    followed by nan lines.
    """
    lines = text.splitlines()
    out = []
    for line in reversed(lines):
        m = BATCH_RE.match(line)
        if m and len(out) < window:
            ts, epoch, batch, loss = m.group(1), int(m.group(2)), int(m.group(3)), float(m.group(4).strip())
            out.append((batch, epoch, loss, ts))
        if m:
            break
    out.reverse()
    return out


def mem_snaps(text, n=6):
    out = []
    for m in MEM_RE.finditer(text):
        out.append(m.group(1).strip())
    return out[-n:]


def metrics():
    p = RUN_DIR / "metrics.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(errors="replace"))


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
    print(f"    shape={tuple(t.shape)} dtype={t.dtype}")
    print(f"    finite={finite}")
    print(f"    min={float(t.min()):.6e} max={float(t.max()):.6e}")
    print(f"    mean={float(t.mean()):.6e} absmean={float(t.abs().mean()):.6e}")
    if not finite:
        bad = (~torch.isfinite(t)).nonzero(as_tuple=False)
        print(f"    non-finite positions (first 50): {bad[:50].tolist()}")


def _dump_tensor_blob(label, blob):
    if blob is None:
        print(f"  {label}: n/a")
        return
    if isinstance(blob, dict):
        print(f"  {label} (dict, keys={list(blob.keys())}):")
        for k, v in blob.items():
            _dump_tensor_blob(f"    {k}", v)
        return
    if isinstance(blob, list):
        print(f"  {label} (list, len={len(blob)}):")
        for i, item in enumerate(blob[:20]):
            _dump_tensor_blob(f"    [{i}]", item)
        if len(blob) > 20:
            print(f"    ... ({len(blob) - 20} more items)")
        return
    if isinstance(blob, torch.Tensor):
        _tensor_report(label, blob)
        return
    print(f"  {label}: {blob}")


def _full_last_pt_inspection():
    """Inspect every tensor in last.pt and print exactly what is there.

    This is the fail-safe path: if the trainer did not save the expected
    bad-batch keys, we still dump whatever tensors are present so the Kaggle
    cell can show what went wrong from the saved file.
    """
    if not LAST_PT.exists():
        print("  (no last.pt)")
        return
    try:
        blob = torch.load(LAST_PT, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001
        print(f"  load_error: {type(exc).__name__}: {exc}")
        return

    print("  last.pt top-level keys:", list(blob.keys()) if isinstance(blob, dict) else type(blob).__name__)
    _dump_tensor_blob("last.pt", blob)


def main():
    if not RUN_LOG.exists():
        print(f"[diag] no {RUN_LOG}")
        sys.exit(0)

    text = tail(RUN_LOG)
    region = newest_nan_region(text)
    nans = nan_lines(text)

    print("=" * 80)
    print("[diag] live-run diagnostic from train.log")
    print("=" * 80)

    if region["first_nan_batch"] is not None:
        print(f"[diag] first bad batch in this run: {region['first_nan_batch']}")
        print(f"[diag] first bad batch time         : {region['first_nan_ts']}")
        print(f"[diag] last bad batch in this run   : {region['last_nan_batch']}")
        print(f"[diag] last bad batch time          : {region['last_nan_ts']}")
        print(f"[diag] bad batches in this run      : {region['nan_count']}")
        print("-" * 80)
        print("bad batch lines (newest 12):")
        for batch, line in nans[-12:]:
            print(f"  batch {batch:>4d}  {line}")
    else:
        print("[diag] no non-finite lines in the last 240 lines of train.log")

    if region["last_clean"] is not None:
        batch, epoch, loss, ts = region["last_clean"]
        print("-" * 80)
        print("last clean batch before the bad run:")
        print(f"  {ts}  epoch {epoch} batch {batch:>4d} loss {loss:.4f}")
    else:
        print("[diag] no clean batch line found before the bad run in this tail")

    print("-" * 80)
    print("gpu memory snapshots:")
    snaps = mem_snaps(text)
    if snaps:
        for s in snaps:
            print(f"  {s}")
    else:
        print("  (none in this tail)")

    m = metrics()
    if m:
        print("-" * 80)
        print("metrics.json:")
        print(f"  loss_before : {m.get('loss_before')}")
        print(f"  loss_after  : {m.get('loss_after')}")
        print(f"  best_val    : {m.get('best_val')}")
        print(f"  best_epoch  : {m.get('best_epoch')}")
        print(f"  chat_proof  : {m.get('chat_proof')}")
        hist = m.get("history")
        if hist:
            print(f"  history_len: {len(hist)}")
            print(f"  last epoch : {hist[-1]}")
        if m.get("history"):
            last = m["history"][-1]
            if last.get("val") != last.get("val"):
                print("  [diag] last epoch val is nan")
            if last.get("grad_norm") is not None and last["grad_norm"] > 10.0:
                print(f"  [diag] last epoch grad_norm is large: {last['grad_norm']}")
    else:
        print("[diag] no metrics.json yet")

    print("-" * 80)
    print("last.pt inspection:")
    _full_last_pt_inspection()

    print("=" * 80)
    if region["first_nan_batch"] is None:
        print("[diag] tail looks clean. If the GPU is still active, the run may")
        print("[diag] still be moving, or it may have stopped for another reason.")
        return

    if region["last_clean"] is None:
        print("[diag] bad region covers the whole tail.")
        print("[diag] the failure likely started before this 240-line window.")
        return

    print("[diag] clean batches exist, then a bad region started.")
    print("[diag] That usually means one bad batch spread, not a dead model.")
    print("[diag] Next: run the Kaggle cell that reads diag/bad_batch.pt when")
    print("[diag] the trainer has the first bad batch snapshot ready.")


if __name__ == "__main__":
    main()
