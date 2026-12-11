"""题目图像特征（Phase 2）：把 metadata/images 里的 PNG 编码成向量。

命名约定：
  question_<qid>-image_<k>.png   题干图
  analysis_<qid>-image_<k>.png   解析图
每题的图像向量 = 多图 mean（未归一化前）；无图题给零向量 + has_image=0。

用法（需要联网或已缓存 CLIP 权重）：
  HF_ENDPOINT=https://hf-mirror.com python scripts/build_image_features.py

默认模型 openai/clip-vit-base-patch32（约 600MB）；也可 --model openai/clip-vit-large-patch14
或 google/siglip-base-patch16-224（需 transformers>=4.35）。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("MNF_DATA_ROOT", str(ROOT / "data" / "xes3g5m")))
OUT = DATA / "features"


def parse_name(p: Path) -> tuple[str, int]:
    stem = p.stem  # e.g. question_123-image_0
    kind, rest = stem.split("_", 1)
    qid = int(rest.split("-")[0])
    return kind, qid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--num-questions", type=int, default=7652)
    args = ap.parse_args()

    from transformers import AutoProcessor, AutoModel  # 延迟导入，避免污染其它实验

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()

    files = sorted((DATA / "metadata" / "images").glob("*.png"))
    qids = np.zeros(len(files), dtype=np.int64)
    kinds = []
    for i, f in enumerate(files):
        kind, qid = parse_name(f)
        qids[i] = qid
        kinds.append(kind)
    kinds = np.array(kinds)

    feats = []
    with torch.no_grad():
        for st in range(0, len(files), args.batch):
            batch_files = files[st : st + args.batch]
            from PIL import Image

            imgs = [Image.open(f).convert("RGB") for f in batch_files]
            inputs = proc(images=imgs, return_tensors="pt").to(device)
            out = model.get_image_features(**inputs) if hasattr(model, "get_image_features") else model(**inputs).pooler_output
            feats.append(out.float().cpu())
    feats = torch.cat(feats).numpy()
    feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)

    n = args.num_questions
    img_q = np.zeros((n, feats.shape[1]), dtype=np.float32)
    has_img = np.zeros(n, dtype=np.int8)
    for qid in np.unique(qids):
        m = qids == qid
        mv = feats[m].mean(0)
        img_q[qid] = mv / (np.linalg.norm(mv) + 1e-8)
        has_img[qid] = 1
    # 题干图 / 解析图分开也存一份，便于消融
    for kind in ["question", "analysis"]:
        sel = kinds == kind
        per_q = np.zeros((n, feats.shape[1]), dtype=np.float32)
        for qid in np.unique(qids[sel]):
            m = (qids == qid) & sel
            mv = feats[m].mean(0)
            per_q[qid] = mv / (np.linalg.norm(mv) + 1e-8)
        np.save(OUT / f"image_{kind}.npy", per_q)
    np.save(OUT / "image_all.npy", img_q)
    np.save(OUT / "image_has.npy", has_img)
    print(f"images {len(files)} -> dim {feats.shape[1]}; questions with image {int(has_img.sum())}")
    print(f"saved {OUT}/image_all.npy, image_question.npy, image_analysis.npy, image_has.npy")


if __name__ == "__main__":
    main()
