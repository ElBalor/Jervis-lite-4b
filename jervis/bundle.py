"""Build a self-contained, offline deploy folder for one Jervis model.

    from jervis.bundle import build_bundle
    build_bundle("runs/jervis-4b/merged", "dist/jervis-lite-4b")

or from a terminal:

    python scripts/make_bundle.py --src runs/jervis-4b/merged --quantize

THE RULE (per model, per lane):
  * The trainer merges best-epoch into ONE plain weight set -- that folder
    IS the model. No separate base to download, no adapter to assemble.
  * The deploy folder is that merged model, copied whole, PLUS the code
    that runs it (the `jervis` package), PLUS two tiny launchers:
    `run.py` (cross-platform, sets HF_HUB_OFFLINE=1, loads the folder
    next to it, opens chat) and `requirements.txt` (the four PyPI libs).
  * No zip. No hub. No Colab. Share the folder; the recipient runs:

        pip install -r requirements.txt
        python run.py

    or talks to the model folder directly from a checkout:
        python -m jervis.chat --model <this folder>

Eternal KV rides inside the model copy (`eternal_kv/`), exactly as in
`merged/`; `HFBrain` re-attaches on load and `save_eternal` writes the
live diary back into the SAME folder, so the recipient's model keeps
its own persistent memory locally.

The source folder is never modified. `Code (installed pypi deps): ...`
is printed at the end; the *model* never leaves the folder.
"""

from __future__ import annotations

import json
import pathlib
import shutil

# Every library the loader imports at runtime, all from PyPI. Kept in sync
# with pyproject.toml; the bundle's requirements.txt pins the same floors.
# Nothing is set up by hand and nothing is imported from a sibling folder.
REQUIREMENTS = (
    "transformers>=4.44,<5",
    "torch",
    "numpy",
    "pillow",
    "safetensors",
    "necrograft>=0.2.4",
    "qsa-attention>=0.3.9",
    "elbalor-neuron>=0.2.13",
    "mirror-dimension>=0.3.3",
    "phantom-gate>=1.0.0",
    "bitsandbytes  # only needed for the 4-bit copy",
)


def _identity(folder):
    f = pathlib.Path(folder) / "jervis_identity.json"
    if f.exists():
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}
    return {}


def _variant_of(folder, ident):
    v = str(ident.get("variant", "")).lower()
    if v in ("0.5b", "4b"):
        return v
    try:
        from scripts.clean_merged import _variant_from_config
        return _variant_from_config(pathlib.Path(folder))
    except Exception:  # noqa: BLE001
        return "4b"


def _read_lines(path):
    return path.read_text(encoding="utf-8", errors="ignore").splitlines()


def _copy_package_files(bundle):
    """Copy the `jervis` package source (the loader code) into the bundle.

    Resolved from this module's own location, so the bundle works whether
    `jervis` is imported from a checkout or an installed package."""
    src = pathlib.Path(__file__).resolve().parent
    dst = pathlib.Path(bundle) / "jervis"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for f in src.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(src)
        if any(p in ("__pycache__",) for p in rel.parts):
            continue
        if f.suffix not in (".py", ".html", ".txt"):
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
        copied += 1
    if copied == 0 or not (dst / "brain.py").exists():
        raise RuntimeError(f"bundle: jervis loader code not found under {src}")
    return copied


_RUN_PY = '''"""Jervis-lite deploy launcher -- works fully offline.

Usage (from this folder):

    python run.py            # interactive chat
    python run.py --smoke    # scripted 3-turn proof, then exit

This folder IS the model: plain merged weights + born head + complex
graft + Eternal KV diary + sensory SNN, all inside ``model/``. Nothing
is downloaded: ``HF_HUB_OFFLINE=1`` is set before transformers loads,
the tokenizer/model come from the local folder only, and the only
network use left is `pip install -r requirements.txt` (once).

Memory is persistent and local: every turn's KV is committed to the
diary inside ``model/eternal_kv/`` and flushed back to this folder on
exit (chat) / after every turn (server), so the next run remembers.
"""

from __future__ import annotations

import os
import sys

# Offline first: no hub calls, ever, after the one-time pip install.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)          # the bundled loader code, next to model/
MODEL = os.path.join(HERE, "model")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--smoke" in argv:
        from jervis.chat import main as chat_main
        return chat_main(["--model", MODEL, "--smoke"])
    from jervis.chat import main as chat_main
    return chat_main(["--model", MODEL])


if __name__ == "__main__":
    raise SystemExit(main())
'''

_RUN_SH = '''#!/usr/bin/env bash
# Jervis-lite deploy launcher (Linux/macOS). Windows: python run.py
set -e
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec python run.py "$@"
'''

_README_TMPL = """# {name} -- deployable folder (offline, no hub, no zip)

This folder IS the model. Two lanes exist and they are separate models,
never mixed: **{disp}** here is a *{kind}*. Talk to it and it answers as
{ident_name} ({params}) -- the lane's identity travels inside the folder
(`model/jervis_identity.json`), so it can never introduce itself as the
other lane.

## Run it (any terminal, offline)

```bash
pip install -r requirements.txt   # one time, the four libs from PyPI
python run.py                     # talk to it (multi-turn chat)
python run.py --smoke             # scripted proof, then exit
```

Or from a Jervis-lite checkout:

```bash
python -m jervis.chat --model ./model
python -m jervis.server --backend hf --model ./model   # voice/UI server
```

Nothing is downloaded at run time: `run.py` sets `HF_HUB_OFFLINE=1` and
loads strictly from `model/`. No Hub account, no Colab, no base-model
fetch -- the merged weights are already here.

## What is inside

| path | what |
|---|---|
| `model/` | the ONE merged model: plain folded weights (base + best graft), tokenizer, config, model card, `jervis_identity.json` |
| `model/born_head.pt` | Born readout graft (re-attached on load) |
| `model/complex_graft.pt` | complex QSA + Elbàlor neuron adapters (the full neuron) |
| `model/eternal_kv/` | Eternal KV diaries: persistent memory, reloaded on load, written back on exit/every turn |
| `model/sensory.pt` | in-run trained Whisper SNN sensory encoder |
| `jervis/` | the bundled loader code (same code the trainer shipped with) |
| `run.py` / `run.sh` | offline launchers: `python run.py` and you're talking |

## Memory (Eternal KV / Eternal RoPE)

Active on every forward, train and inference alike: grafted layers read
the diary and commit each step's raw KV; keys are tag-rotated, values
de-rotated on read, so retrieval is exact. The diary persists inside
`model/eternal_kv/` and is flushed back after chat/server turns, so
memory survives restart. Honest scope: it augments the complex path
beside the backbone's live cache today (full replacement is the named
next step).

## Lanes (never merge the lanes together)

- **Jervis-lite 0.5B** -- purely conversational, its own lane.
- **Jervis-lite 4B** -- conversational AND agentic (tool/think/reply
  loop, full proto-AGI surface) when served with the agent loop:
  `python -m jervis.server --backend hf --model ./model --agentic`.

Created by Elbàlor · S.T.A.R.L.A.B xAI.

## Standing specification (must-have)

`ARCHITECTURE_SPEC.md` in this folder is the non-negotiable Elbàlor stack
specification: exactly four PyPI packages (`necrograft`, `mirror-dimension`,
`qsa-attention`, `elbalor-neuron`); Jervis/Nematron are apps, never
published; mechanism files byte-identical to the published wheel; states
stay separate; AdamW pretraining / SGD-momentum continual learning. Any
change that violates a line there is wrong, regardless of what it improves.
"""


def _copy_spec(dst, log):
    """Copy ARCHITECTURE_SPEC.md into the bundle (must-have, verbatim).

    Search order: repo root next to the `jervis` package (the normal
    checkout / Drive layout), then the GRIMOIRE root one level up, then
    the working directory. If none is found the bundle still builds, but
    loudly -- and the README says the spec ships with the repo. Returns
    the path written, or None."""
    here = pathlib.Path(__file__).resolve()
    candidates = [
        here.parent.parent / "ARCHITECTURE_SPEC.md",   # Jervis-lite-4b/
        here.parent.parent.parent / "ARCHITECTURE_SPEC.md",  # GRIMOIRE/
        pathlib.Path.cwd() / "ARCHITECTURE_SPEC.md",
    ]
    for c in candidates:
        if c.is_file():
            target = pathlib.Path(dst) / "ARCHITECTURE_SPEC.md"
            shutil.copy2(c, target)
            log(f"[bundle] ARCHITECTURE_SPEC.md (must-have) -> {target}")
            return target
    log("[bundle] WARNING ARCHITECTURE_SPEC.md not found next to the "
        "package -- bundle built WITHOUT the standing spec. Copy it "
        "next to jervis/ and rebuild.")
    return None


def build_bundle(src, dst, variant=None, include_code=True, log=print):
    """Copy a merged model folder into a self-contained deploy folder.

    src: merged/ (plain folded weights + sidecars). Never modified.
    dst: destination folder (created; wiped if it exists).
    Returns an info dict.
    """
    src = pathlib.Path(src)
    if not (src / "config.json").exists():
        raise FileNotFoundError(f"{src} is not a model folder (no config.json)")
    dst = pathlib.Path(dst)
    # Guard: wiping dst must never delete src. A source inside (or equal
    # to) the destination would be rmtree'd before copytree reads it.
    _src_r, _dst_r = src.resolve(), dst.resolve()
    if _src_r == _dst_r or _dst_r in _src_r.parents:
        raise ValueError(
            f"build_bundle: source {src} is inside destination {dst} -- "
            "wiping the destination would delete the model before copying. "
            "Put the source in a sibling folder instead.")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    model_dst = dst / "model"

    def _ignore(_dir, names):
        return [n for n in names if n in ("__pycache__", ".git")
                or n.endswith((".bak-clean",))]

    shutil.copytree(src, model_dst, ignore=_ignore)
    ident = _identity(model_dst)
    var = (variant or _variant_of(model_dst, ident)).lower()
    if "0.5" in var:
        var = "0.5b"
    ident_name = ident.get("name") or f"Jervis-lite {var.upper()}"
    params = ident.get("parameters") or ("half a billion" if var == "0.5b"
                                          else "4 billion")
    is_05 = var == "0.5b"

    # The loader must load THIS lane's identity: if the source folder is
    # pre-identity (no jervis_identity.json), write the correct one now
    # so the bundle is self-describing on any machine.
    id_file = model_dst / "jervis_identity.json"
    if not id_file.exists():
        id_file.write_text(json.dumps({
            "name": ident_name, "variant": var, "parameters": params,
            "creator": "Elb\u00e0lor", "company": "S.T.A.R.L.A.B xAI",
            "note": "written by jervis.bundle (inferred from config)",
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"[bundle] jervis_identity.json written into bundle: {var}")

    code_files = _copy_package_files(dst) if include_code else 0
    spec_file = _copy_spec(dst, log)
    (dst / "run.py").write_text(_RUN_PY, encoding="utf-8")
    (dst / "run.sh").write_text(_RUN_SH, encoding="utf-8")
    (dst / "requirements.txt").write_text(
        "# Jervis-lite deploy bundle -- one-time install, fully offline after.\n"
        "# The MODEL is in this folder; only the four libraries come from PyPI.\n"
        + "\n".join(REQUIREMENTS) + "\n", encoding="utf-8")
    (dst / "README.md").write_text(_README_TMPL.format(
        name=ident_name,
        disp="JERVIS-LITE 0.5B" if is_05 else "JERVIS-LITE 4B",
        kind=("purely conversational lane" if is_05
              else "conversational + agentic flagship lane"),
        ident_name=ident_name, params=params), encoding="utf-8")

    size_mb = round(sum(f.stat().st_size for f in dst.rglob("*")
                          if f.is_file()) / 1e6, 1)
    info = {"bundle_dir": str(dst), "model_dir": str(model_dst),
            "variant": var, "name": ident_name, "parameters": params,
            "code_files": code_files, "spec": str(spec_file) if spec_file else None,
            "mb": size_mb,
            "entrypoint": "python run.py  (or: python -m jervis.chat --model ./model)"}
    log(f"[bundle] {ident_name} ({var}) -> {dst} ({size_mb} MB) "
        f"-- folder IS the model, no zip, no hub")
    log(f"[bundle] run: cd {dst} && python run.py")
    return info
