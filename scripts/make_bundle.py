"""Build the deployable folder for one merged Jervis model. No zip.

    python scripts/make_bundle.py --src runs/jervis-0.5b/merged
    python scripts/make_bundle.py --src runs/jervis-4b/merged --quantize

Output (a plain folder you hand to anyone -- they just run it):

    dist/jervis-lite-0.5b/            (or jervis-lite-4b/)
        model/                        the ONE merged model (or 4-bit copy
                                      with --quantize)
        jervis/                       bundled loader code
        run.py / run.sh               offline launchers
        requirements.txt              one-time pip install
        README.md                     who this is, how to run it

The recipient: `pip install -r requirements.txt && python run.py`.
No Hub, no Colab, no base-model download -- ever.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from jervis.bundle import build_bundle  # noqa: E402
from scripts.package_model import quantise  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", required=True, help="the merged/ folder")
    ap.add_argument("--out", default="dist", help="parent of the bundle folder")
    ap.add_argument("--name", default=None,
                    help="bundle folder name (default jervis-lite-<variant>)")
    ap.add_argument("--variant-name", default=None, help="'0.5b' or '4b'")
    ap.add_argument("--quantize", action="store_true",
                    help="bundle the 4-bit NF4 copy too (needs CUDA + bitsandbytes)")
    args = ap.parse_args()

    src = pathlib.Path(args.src)
    if not (src / "config.json").exists():
        raise SystemExit(f"{src} is not a model folder (no config.json)")

    from scripts.clean_merged import clean as clean_merged
    clean_merged(str(src), args.variant_name)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ident_file = src / "jervis_identity.json"
    variant = args.variant_name or "4b"
    if ident_file.exists():
        try:
            variant = str(json.loads(
                ident_file.read_text(encoding="utf-8")).get("variant", variant))
        except Exception:  # noqa: BLE001
            pass
    tag = "0.5b" if variant.lower() in ("0.5b", "0.5") else "4b"
    name = args.name or f"jervis-lite-{tag}"

    bundles = []
    full = build_bundle(str(src), str(out / name), variant=tag)
    bundles.append(full)
    print(json.dumps(full, indent=2))

    if args.quantize:
        qdir = out / f"{name}-4bit"
        # Quantize into a SIBLING temp folder, never inside qdir/:
        # build_bundle wipes its destination before copying, so a source
        # nested under the destination would be deleted first (that was
        # the Colab crash: quantize wrote qdir/model, build_bundle
        # rmtree'd qdir, then copytree found nothing).
        qmodel = out / f"{name}-4bit-model"
        ok, msg = quantise(str(src), str(qmodel), bits=4)
        print(f"[quantize] {'ok' if ok else 'skipped'} -- {msg}")
        if ok:
            try:
                qb = build_bundle(str(qmodel), str(qdir), variant=tag)
            finally:
                if qmodel.exists():
                    import shutil as _shutil
                    _shutil.rmtree(qmodel, ignore_errors=True)
            bundles.append(qb)
            print(json.dumps(qb, indent=2))

    print(json.dumps({"bundles": bundles}, indent=2))
    print(f"[bundle] share the FOLDER (no zip): {out / name}")
    print(f"[bundle] recipient runs: pip install -r requirements.txt && python run.py")


if __name__ == "__main__":
    main()
