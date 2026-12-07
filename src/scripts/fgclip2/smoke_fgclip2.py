#!/usr/bin/env python3
"""Load FG-CLIP 2 and embed one keyframe. Does not write shards."""
from __future__ import annotations

import os
from pathlib import Path

import torch
import transformers
from PIL import Image

from src.host_model.fgclip2_runtime import FGClip2Embedder

KF = Path("/keyframes")
EXTS = {".webp", ".jpg", ".jpeg", ".png"}


def main() -> None:
    print("torch", torch.__version__, "cuda", torch.cuda.is_available())
    print("transformers", transformers.__version__)
    name = next(
        e.name
        for e in os.scandir(KF)
        if e.is_file() and Path(e.name).suffix.lower() in EXTS
    )
    print("image", name)
    embedder = FGClip2Embedder(model_path="/model", device="cuda:0")
    vec = embedder.embed_image(Image.open(KF / name))
    print("ok", "shape", tuple(vec.shape), "norm", float((vec**2).sum() ** 0.5))


if __name__ == "__main__":
    main()
