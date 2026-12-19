"""Post-merge quantization: one model, deployable anywhere.

    from jervis.quantize import quantize_folder
    quantize_folder("runs/jervis-4b/merged", "runs/jervis-4b/merged-quant")

Reads the full-precision merged folder (already folded -- base + best
graft in ONE plain weight set) and writes a sibling folder with 4-bit
NF4 weights. Everything else -- tokenizer, config, ``complex_graft.pt``,
``born_head.pt``, ``eternal_kv/``, ``sensory.pt``, ``jervis_identity.json``
-- is copied unchanged, because those sidecars are compute, not storage:
the complex branch and the Born head are part of the model, and the diary
is its persistent memory. Only the plain linear weights shrink.

Needs a CUDA GPU + bitsandbytes, and says so loudly when they are absent.
It never pretends a quantized copy exists when it does not.
"""

from __future__ import annotations

import json
import pathlib
import shutil

_SKIP_SUFFIXES = (".safetensors",)


def _copy_sidecars(src, dst):
    """Copy everything that is not a weight shard, plus the identity.

    Never copies config.json (or generation_config.json): the quantized
    folder's config is written by save_pretrained from the loaded
    quantized model and carries the bitsandbytes quantization_config
    the loader needs to rebuild 4-bit layers. Overwriting it with the
    full-precision source config made the 4-bit folder unloadable --
    plain Linear layers met flat NF4-packed tensors."""
    src, dst = pathlib.Path(src), pathlib.Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.rglob("*"):
        if not f.is_file():
            continue
        if f.suffix in _SKIP_SUFFIXES or f.name in (
                "model.safetensors.index.json", "config.json",
                "generation_config.json"):
            continue
        target = dst / f.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)


def quantize_folder(src, dst, bits=4):
    """Write a quantized copy of a merged folder. Returns an info dict.

    Raises RuntimeError with an actionable message when CUDA/bitsandbytes
    are unavailable, FileNotFoundError when the source is not a model.
    """
    import torch
    src = pathlib.Path(src)
    if not (src / "config.json").exists():
        raise FileNotFoundError(f"{src} is not a model folder (no config.json)")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "no CUDA device: bitsandbytes NF4 quantization needs a GPU. "
            "Run this on Colab (T4 is enough) or any CUDA machine; the "
            "full-precision merged/ folder deploys as-is everywhere else.")
    try:
        from transformers import (AutoModelForCausalLM, AutoModelForImageTextToText,
                                  AutoTokenizer, BitsAndBytesConfig)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"transformers unavailable: {exc}") from exc
    try:
        import bitsandbytes  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "bitsandbytes not installed: pip install bitsandbytes") from exc

    dst = pathlib.Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)

    cfg = BitsAndBytesConfig(
        load_in_4bit=(bits == 4), load_in_8bit=(bits == 8),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16)
    # VL checkpoints (Qwen3-VL) cannot load as causal LMs. Detect from
    # the saved config so a merged VL folder quantizes with the right class.
    _is_vl = "vl" in str(src).lower() or "vision" in str(src).lower()
    try:
        _cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
        _mt = str(_cfg.get("model_type", "")).lower()
        _archs = " ".join(str(x).lower() for x in _cfg.get("architectures", []))
        _is_vl = _is_vl or "vl" in _mt or "vision" in _mt or "vl" in _archs or "vision" in _archs
    except Exception:  # noqa: BLE001
        pass
    _ModelCls = AutoModelForImageTextToText if _is_vl else AutoModelForCausalLM
    model = _ModelCls.from_pretrained(
        str(src), quantization_config=cfg, device_map={"": 0},
        torch_dtype=torch.float16)
    model.save_pretrained(str(dst), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(src)).save_pretrained(str(dst))
    del model
    torch.cuda.empty_cache()

    _copy_sidecars(src, dst)

    # The copy IS the same model, smaller: tell the folder so, in place.
    id_file = dst / "jervis_identity.json"
    meta = {}
    if id_file.exists():
        try:
            meta = json.loads(id_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - identity copy already made
            meta = {}
    meta["quantized"] = f"{bits}-bit NF4 (bitsandbytes); sidecars unchanged"
    meta["quantized_from"] = str(src.resolve())
    id_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                       encoding="utf-8")

    size_before = sum(f.stat().st_size for f in src.rglob("*") if f.is_file())
    size_after = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file())
    return {"bits": bits, "quant_type": "nf4" if bits == 4 else "int8",
            "src_mb": round(size_before / 1e6, 1),
            "dst_mb": round(size_after / 1e6, 1),
            "dir": str(dst)}
