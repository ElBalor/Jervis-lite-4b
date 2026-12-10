"""Clean an existing merged/ folder IN PLACE -- no retrain needed.

    python scripts/clean_merged.py --src runs/jervis-0.5b/merged
    python scripts/clean_merged.py --src runs/jervis-0.5b/merged --variant-name 0.5b

Two repairs, both safe on a finished model:

1. Strip orphan graft tensors. Checkpoints saved before necrograft 0.2.4
   carry ``.proj`` / ``.g_scaled`` keys (the additive merge's residual-audit
   buffers) inside the safetensors shards. Vanilla Qwen2 loaders warn
   "some weights not used" about them. They are not part of the model --
   the folded weight IS the model -- so they are deleted from every shard
   and the shard index is rewritten.

2. Write ``jervis_identity.json`` when missing, inferred from the
   checkpoint's own config (param count), so it serves with the correct
   0.5B/4B system prompt immediately. ``--variant-name`` overrides.

Originals are backed up to ``<src>.bak-clean/`` next to the folder first.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil

ORPHAN_SUFFIXES = (".proj", ".g_scaled")


def _variant_from_config(folder):
    """0.5b / 4b from the checkpoint's own config.json dimensions."""
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    hidden = cfg.get("hidden_size") or 0
    layers = cfg.get("num_hidden_layers") or 0
    inter = cfg.get("intermediate_size") or 0
    vocab = cfg.get("vocab_size") or 0
    # Rough decoder estimate: enough to separate 0.5B from 4B decisively.
    est = layers * (4 * hidden * hidden + 3 * hidden * inter) + 2 * vocab * hidden
    return "0.5b" if est < 1_500_000_000 else "4b"


def clean(folder, variant_name=None):
    folder = pathlib.Path(folder)
    if not (folder / "config.json").exists():
        raise SystemExit(f"{folder} is not a model folder (no config.json)")
    from safetensors.torch import load_file, save_file

    backup = folder.with_name(folder.name + ".bak-clean")
    if backup.exists():
        shutil.rmtree(backup)
    shutil.copytree(folder, backup)
    print(f"[clean] backup -> {backup}")

    removed = 0
    shards = sorted(folder.glob("model*.safetensors"))
    index_path = folder / "model.safetensors.index.json"
    index = (json.loads(index_path.read_text(encoding="utf-8"))
             if index_path.exists() else {"weight_map": {}})
    weight_map = dict(index.get("weight_map", {}))

    for shard in shards:
        state = load_file(str(shard))
        keep = {k: v for k, v in state.items()
                if not k.endswith(ORPHAN_SUFFIXES)}
        dropped = [k for k in state if k not in keep]
        removed += len(dropped)
        if dropped:
            if keep:
                save_file(keep, str(shard), metadata={"format": "pt"})
            else:
                shard.unlink()
                weight_map = {k: v for k, v in weight_map.items()
                              if v != shard.name}
            print(f"[clean] {shard.name}: removed {len(dropped)} orphan tensors")
    if removed and index_path.exists():
        index["weight_map"] = weight_map
        index["metadata"] = {"total_size": sum(
            folder.joinpath(f).stat().st_size
            for f in set(weight_map.values()))}
        index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"[clean] removed {removed} orphan tensors total")

    id_file = folder / "jervis_identity.json"
    variant = (variant_name or "").lower() or None
    if not id_file.exists():
        variant = variant or _variant_from_config(folder)
        id_file.write_text(json.dumps({
            "name": f"Jervis-lite {variant.upper()}",
            "variant": variant,
            "parameters": "half a billion" if variant == "0.5b" else "4 billion",
            "creator": "Elb\u00e0lor",
            "company": "S.T.A.R.L.A.B xAI",
            "note": "written by scripts/clean_merged.py (inferred from config)",
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[clean] jervis_identity.json written: variant {variant}")
    else:
        print("[clean] jervis_identity.json already present, untouched")
    return {"removed": removed, "folder": str(folder),
            "variant": variant or "existing"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", required=True, help="the merged/ folder to clean")
    ap.add_argument("--variant-name", default=None,
                    help="4b or 0.5b (default: inferred from config.json)")
    args = ap.parse_args()
    print(json.dumps(clean(args.src, args.variant_name), indent=2))


if __name__ == "__main__":
    main()
