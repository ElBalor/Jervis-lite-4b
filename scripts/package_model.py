"""Package a merged Jervis build for people. NO ZIP -- a folder only.

    python scripts/package_model.py --src runs/jervis-0.5b/merged --quantize

Produces, in ``dist/`` (plain folders, no zip anywhere):

    <name>/              the self-contained deploy folder: model/ (the ONE
                          merged model) + jervis/ loader code + run.py +
                          requirements.txt + README.md
    <name>-4bit/         same, with the 4-bit NF4 model (with --quantize)

Anyone who gets the folder: ``pip install -r requirements.txt`` once, then
``python run.py`` -- fully offline, no Hub, no Colab, no base-model fetch.

(This used to zip ``dist/``; the user rule is folder-only, so the zip code
is gone and this script now delegates to ``jervis.bundle``.)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))


def _size(path):
    p = pathlib.Path(path)
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def quantise(src, dest, bits=4):
    """NF4/INT8 quantised copy. Returns (ok, message).

    Delegates to jervis.quantize.quantize_folder (the same code train.py
    --quantize uses) so the offline folder and the training-time copy can
    never drift apart: plain weights shrink, every sidecar (complex
    graft, born head, Eternal KV diary, sensory SNN, identity) travels
    unchanged.
    """
    try:
        from jervis.quantize import quantize_folder
    except Exception as exc:  # noqa: BLE001
        return False, f"jervis.quantize unavailable: {exc}"
    try:
        info = quantize_folder(str(src), str(dest), bits=bits)
        return True, f"{bits}-bit written to {dest} ({info['dst_mb']:.0f} MB)"
    except Exception as exc:  # noqa: BLE001 - report, never fake it
        return False, f"{type(exc).__name__}: {exc}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default="runs/jervis-0.5b/merged")
    ap.add_argument("--out", default="dist")
    ap.add_argument("--name", default=None,
                    help="bundle folder name (default jervis-lite-<variant>)")
    ap.add_argument("--quantize", action="store_true")
    ap.add_argument("--bits", type=int, default=4, choices=[4, 8])
    args = ap.parse_args()

    src = pathlib.Path(args.src)
    if not (src / "config.json").exists():
        raise SystemExit(f"{src} is not a model folder")

    from scripts.clean_merged import clean as clean_merged
    clean_merged(str(src))

    ident = {}
    idf = src / "jervis_identity.json"
    if idf.exists():
        try:
            ident = json.loads(idf.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            ident = {}
    variant = str(ident.get("variant", "4b")).lower()
    tag = "0.5b" if variant in ("0.5b", "0.5") else "4b"
    name = args.name or f"jervis-lite-{tag}"

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from jervis.bundle import build_bundle
    report = {"name": name, "variant": tag, "source": str(src)}

    full = build_bundle(str(src), str(out / name), variant=tag)
    report["full"] = full
    print(json.dumps(full, indent=2))

    if args.quantize:
        qmodel = out / f"{name}-{args.bits}bit-model"
        ok, msg = quantise(str(src), str(qmodel), args.bits)
        print(f"[quantise] {'ok' if ok else 'skipped'} -- {msg}")
        report["quantised"] = ok
        report["quantised_note"] = msg
        if ok:
            qb = build_bundle(str(qmodel), str(out / f"{name}-{args.bits}bit"),
                              variant=tag)
            shutil.rmtree(qmodel)
            report["quantised_bundle"] = qb
            print(json.dumps(qb, indent=2))

    report["note"] = ("folder-only distribution (no zip): share the "
                      "folder; recipient runs pip install -r "
                      "requirements.txt && python run.py (offline)")
    (out / "package.json").write_text(json.dumps(report, indent=2),
                                      encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
