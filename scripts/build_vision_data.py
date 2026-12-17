"""Build small image / video instruction slices for Jervis-lite VL-4B.

Run this on Colab or Kaggle, not on a laptop: it streams a small slice of an
open vision dataset and saves the images locally, then writes chat rows with
an ``image`` path on the user turn. Keep the slice small (a few hundred rows)
so training fits a T4.

Sources (choose with --source):
    vqav2    images + questions + short answers     (HuggingFaceM4/VQAv2)
    gqa      images + compositional questions       (lmms-lab/GQA)
    textvqa  images with scene text                 (facebook/textvqa)
    video    video clips + QA (frame folder mode)   (lmms-lab/Video-MME)
    local    your own folder: --images path --manifest jsonl

Output: data/vision_sft.jsonl, one row per sample:
    {"messages":[{user, image: "data/vision/images/xxx.jpg"}, {assistant}],
     "frames": [paths] (video only), "source": ...}

Usage:
    python scripts/build_vision_data.py --source vqav2 --limit 200
    python scripts/build_vision_data.py --source local --images mypics --limit 50
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "vision_sft.jsonl"
IMG_DIR = ROOT / "data" / "vision" / "images"
O, C = "<" + "think>", "</" + "think>"
SYS = (
    "You are Jervis-lite VL-4B, the agentic and conversational model of "
    "S.T.A.R.L.A.B xAI, created by Elbàlor. You can see images and video. "
    "Describe only what the frame shows. Do not invent faces or names. If the "
    "image is unclear, say so. Never claim to be Qwen, Alibaba or Tongyi."
)


def _row(user, answer, think_steps, image=None, frames=None, source=""):
    content = O + "\n" + "\n".join(think_steps) + f"\n{C}\n\n" + answer
    rec = {
        "messages": [
            {"role": "system", "content": SYS},
            {"role": "user", "content": user},
            {"role": "assistant", "content": content},
        ],
        "category": f"vision_{source}",
        "source": source,
    }
    if image:
        rec["messages"][1]["image"] = str(image)
    if frames:
        rec["frames"] = [str(f) for f in frames]
    return rec


def save_image(img, name):
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    path = IMG_DIR / name
    if not path.exists():
        img.convert("RGB").save(path, quality=88)
    return path


def from_hf(source, limit):
    from datasets import load_dataset
    spec = {
        "vqav2": ("lmms-lab/VQAv2", "validation", "image", "question", "multiple_choice_answer"),
        "textvqa": ("lmms-lab/TextVQA", "validation", "image", "question", "answers"),
    }[source]
    name, split, img_k, q_k, a_k = spec
    ds = load_dataset(name, split=split, streaming=True)
    rows = []
    for i, ex in enumerate(ds):
        if i >= limit:
            break
        img = ex[img_k]
        path = save_image(img, f"{source}_{i:05d}.jpg")
        q = str(ex[q_k]).strip()
        a = ex[a_k]
        if isinstance(a, list):
            a = a[0] if a else ""
        a = str(a).strip()
        if not q or not a:
            continue
        rows.append(_row(
            q, a.capitalize() if a.islower() else a,
            ["Look at the image.", "Answer only from what is visible."],
            image=path, source=source))
    return rows


def from_local(images_dir, manifest=None, limit=100):
    d = pathlib.Path(images_dir)
    if not d.exists():
        raise SystemExit(f"no such folder: {d}")
    rows = []
    items = []
    if manifest:
        items = [json.loads(l) for l in pathlib.Path(manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        for p in sorted(d.glob("*")):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                items.append({"path": str(p), "question": "Describe what you see in one line.",
                              "answer": "", "prompt_followup": True})
    for i, it in enumerate(items[:limit]):
        if not it.get("answer"):
            # no caption on disk: use a conservative description prompt answer
            continue
        rows.append(_row(it.get("question", "Describe what you see."),
                         it["answer"],
                         ["Look at the image.", "Answer only from what is visible."],
                         image=it["path"], source="local"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["vqav2", "textvqa", "local"], default="vqav2")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--images", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    if args.source == "local":
        rows = from_local(args.images, args.manifest, limit=args.limit)
    else:
        rows = from_hf(args.source, args.limit)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
