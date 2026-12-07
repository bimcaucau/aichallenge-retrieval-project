#!/usr/bin/env python3
"""Shard-parallel FG-CLIP 2 keyframe embedder. Does not touch Qdrant."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IMAGE_EXTS = {".webp", ".jpg", ".jpeg", ".png"}


def parse_frame_name(name: str) -> dict | None:
    stem = Path(name).stem
    parts = stem.split("_")
    if len(parts) < 4:
        return None
    try:
        shot_id = int(parts[2])
        frame_id = int(parts[3])
    except ValueError:
        return None
    return {
        "frame_name": name,
        "video_id": f"{parts[0]}_{parts[1]}",
        "shot_id": shot_id,
        "frame_id": frame_id,
    }


def shard_of(name: str, num_workers: int) -> int:
    return zlib.crc32(name.encode("utf-8")) % num_workers


def load_done(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def load_all_done(job_out: Path) -> set[str]:
    names: set[str] = set()
    for path in job_out.glob("worker-*/done.txt"):
        names |= load_done(path)
    return names


def iter_names(image_dir: Path):
    with os.scandir(image_dir) as it:
        for entry in it:
            if not entry.is_file(follow_symlinks=False):
                continue
            if Path(entry.name).suffix.lower() in IMAGE_EXTS:
                yield entry.name


def write_shard(path: Path, rows: list[dict], vectors) -> None:
    import numpy as np

    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        vectors=np.stack(vectors).astype(np.float32),
        frame_name=np.array([row["frame_name"] for row in rows]),
        video_id=np.array([row["video_id"] for row in rows]),
        shot_id=np.array([row["shot_id"] for row in rows], dtype=np.int32),
        frame_id=np.array([row["frame_id"] for row in rows], dtype=np.int32),
    )
    tmp.replace(path)


def plan_only(image_dir: Path, num_workers: int) -> None:
    counts = [0] * num_workers
    skipped = 0
    for name in iter_names(image_dir):
        if parse_frame_name(name) is None:
            skipped += 1
            continue
        counts[shard_of(name, num_workers)] += 1
    print(
        json.dumps(
            {
                "total": sum(counts),
                "skipped_bad_name": skipped,
                "per_worker": counts,
            },
            indent=2,
        )
    )


def embed_worker(args: argparse.Namespace) -> None:
    import numpy as np
    from PIL import Image, UnidentifiedImageError

    from src.host_model.fgclip2_runtime import FGClip2Embedder

    job_out = Path(args.out_dir)
    out_dir = job_out / f"worker-{args.worker_id:02d}"
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    done_path = out_dir / "done.txt"
    skip_path = out_dir / "skipped.jsonl"
    # Union every worker's done.txt so changing N mid-job does not re-embed.
    done = load_all_done(job_out)

    embedder = FGClip2Embedder(model_path=args.model_path, device=args.device)
    rows: list[dict] = []
    vectors: list = []
    shard_i = len(list(shard_dir.glob("shard-*.npz")))
    processed = 0
    assigned = 0
    resumed = sum(
        1 for name in done if shard_of(name, args.num_workers) == args.worker_id
    )
    t0 = time.time()

    def flush() -> None:
        nonlocal shard_i, rows, vectors
        if not rows:
            return
        write_shard(shard_dir / f"shard-{shard_i:05d}.npz", rows, vectors)
        with done_path.open("a") as fh:
            for row in rows:
                fh.write(row["frame_name"] + "\n")
                done.add(row["frame_name"])
        shard_i += 1
        rows = []
        vectors = []

    image_dir = Path(args.image_dir)
    for name in iter_names(image_dir):
        if shard_of(name, args.num_workers) != args.worker_id:
            continue
        assigned += 1
        if name in done:
            continue
        meta = parse_frame_name(name)
        if meta is None:
            with skip_path.open("a") as fh:
                fh.write(json.dumps({"name": name, "reason": "bad_name"}) + "\n")
            continue
        try:
            with Image.open(image_dir / name) as image:
                vec = embedder.embed_image(image)
        except (UnidentifiedImageError, OSError, RuntimeError, ValueError) as exc:
            with skip_path.open("a") as fh:
                fh.write(
                    json.dumps(
                        {
                            "name": name,
                            "reason": type(exc).__name__,
                            "detail": str(exc),
                        }
                    )
                    + "\n"
                )
            continue
        if getattr(vec, "shape", None) != (1024,):
            vec = np.asarray(vec, dtype=np.float32).reshape(-1)
        rows.append(meta)
        vectors.append(vec)
        processed += 1
        if len(rows) >= args.shard_size:
            flush()
        if processed % 100 == 0:
            elapsed = max(time.time() - t0, 1e-6)
            print(
                f"worker={args.worker_id} embedded={processed} assigned={assigned} "
                f"rate={processed / elapsed:.2f}/s",
                flush=True,
            )

    flush()
    elapsed = time.time() - t0
    summary = {
        "worker_id": args.worker_id,
        "num_workers": args.num_workers,
        "assigned": assigned,
        "embedded_this_run": processed,
        "already_done": resumed,
        "seconds": round(elapsed, 1),
        "device": args.device,
        "model_path": args.model_path,
    }
    (out_dir / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-path", default="./models/fg-clip2-large")
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--shard-size", type=int, default=1024)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.worker_id < 0 or args.worker_id >= args.num_workers:
        raise SystemExit("worker-id must be in [0, num-workers)")
    if args.plan_only:
        plan_only(Path(args.image_dir), args.num_workers)
        return
    embed_worker(args)


if __name__ == "__main__":
    main()
