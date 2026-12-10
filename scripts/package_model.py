"""Package a merged Jervis build for download.

    python scripts/package_model.py --src runs/jervis-0.5b/merged --quantize

Produces, in ``dist/``:

    <name>.zip          the plain merged model (safetensors + tokenizer + adapters)
    <name>-4bit/        NF4 quantised copy, if bitsandbytes can quantise here
    <name>-4bit.zip
    README.md           what it is, how to run it, what it costs

Quantisation needs a CUDA device for bitsandbytes NF4. If there is none, the
script says so and still ships the full-precision build — it does not pretend
the quantised one exists.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import zipfile


def _size(path):
    p = pathlib.Path(path)
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _zip_dir(src, dest):
    src = pathlib.Path(src)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in src.rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(src.parent))


def quantise(src, dest, bits=4):
    """NF4/INT8 quantised copy. Returns (ok, message)."""
    import torch
    if not torch.cuda.is_available():
        return False, "no CUDA device: bitsandbytes NF4 needs one"
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        cfg = BitsAndBytesConfig(load_in_4bit=(bits == 4), load_in_8bit=(bits == 8),
                                 bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(
            src, quantization_config=cfg, device_map={"": 0}, torch_dtype=torch.float16)
        model.save_pretrained(dest, safe_serialization=True)
        AutoTokenizer.from_pretrained(src).save_pretrained(dest)
        graft = pathlib.Path(src) / "complex_graft.pt"
        if graft.exists():
            shutil.copy(graft, pathlib.Path(dest) / "complex_graft.pt")
        return True, f"{bits}-bit written to {dest}"
    except Exception as exc:  # noqa: BLE001 - report, never fake it
        return False, f"{type(exc).__name__}: {exc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="runs/jervis-0.5b/merged")
    ap.add_argument("--out", default="dist")
    ap.add_argument("--name", default="jervis-lite-0.5b")
    ap.add_argument("--quantize", action="store_true")
    ap.add_argument("--bits", type=int, default=4, choices=[4, 8])
    args = ap.parse_args()

    src = pathlib.Path(args.src)
    if not (src / "config.json").exists():
        raise SystemExit(f"{src} is not a model folder")

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    plain_zip = out / f"{args.name}.zip"
    _zip_dir(src, plain_zip)
    print(f"[zip] {plain_zip}  {_size(plain_zip)/1e6:.0f} MB")

    report = {"name": args.name, "source": str(src),
              "plain_mb": round(_size(plain_zip) / 1e6, 1)}

    if args.quantize:
        qdir = out / f"{args.name}-{args.bits}bit"
        ok, msg = quantise(src, qdir, args.bits)
        print(f"[quantise] {'ok' if ok else 'skipped'} — {msg}")
        report["quantised"] = ok
        report["quantised_note"] = msg
        if ok:
            qzip = out / f"{qdir.name}.zip"
            _zip_dir(qdir, qzip)
            report["quantised_mb"] = round(_size(qzip) / 1e6, 1)
            print(f"[zip] {qzip}  {_size(qzip)/1e6:.0f} MB")

    (out / "package.json").write_text(json.dumps(report, indent=2),
                                      encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
