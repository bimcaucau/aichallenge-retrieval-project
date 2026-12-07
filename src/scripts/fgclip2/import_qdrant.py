#!/usr/bin/env python3
"""Upsert FG-CLIP 2 .npz shards into Qdrant. No GPU."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

# uuid5(frame_name) so re-import of the same file overwrites the same point.
POINT_NS = uuid.UUID("6f67c1e2-0a7d-4c8e-9b31-0c11e20a7d4c")
VECTOR_SIZE = 1024
DISTANCE = qmodels.Distance.COSINE


def point_id(frame_name: str) -> str:
    return str(uuid.uuid5(POINT_NS, frame_name))


def iter_shards(out_dir: Path):
    shards = sorted(out_dir.glob("worker-*/shards/shard-*.npz"))
    if not shards:
        raise SystemExit(f"No shards under {out_dir}/worker-*/shards/")
    for path in shards:
        with np.load(path, allow_pickle=True) as data:
            yield path, data["vectors"], data["frame_name"], data["video_id"], data["shot_id"], data["frame_id"]


def as_str(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def collection_exists(client: QdrantClient, name: str) -> bool:
    try:
        client.get_collection(name)
        return True
    except Exception:
        return False


def ensure_collection(client: QdrantClient, name: str, recreate: bool) -> None:
    exists = collection_exists(client, name)
    if exists and recreate:
        client.delete_collection(name)
        exists = False
    if not exists:
        client.create_collection(
            collection_name=name,
            vectors_config=qmodels.VectorParams(size=VECTOR_SIZE, distance=DISTANCE),
        )
        for field, schema in (
            ("frame_name", qmodels.PayloadSchemaType.KEYWORD),
            ("video_id", qmodels.PayloadSchemaType.KEYWORD),
            ("shot_id", qmodels.PayloadSchemaType.INTEGER),
            ("frame_id", qmodels.PayloadSchemaType.INTEGER),
        ):
            client.create_payload_index(name, field, field_schema=schema)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, help="Folder with worker-*/shards/*.npz")
    parser.add_argument("--collection", default="fgclip2")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6333)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the collection. Wipes previous points.",
    )
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    client = QdrantClient(host=args.host, port=args.port, timeout=120)
    ensure_collection(client, args.collection, args.recreate)

    upserted = 0
    batch: list[qmodels.PointStruct] = []

    def flush() -> None:
        nonlocal batch, upserted
        if not batch:
            return
        client.upsert(collection_name=args.collection, points=batch)
        upserted += len(batch)
        print(f"upserted={upserted}", flush=True)
        batch = []

    for path, vectors, names, video_ids, shot_ids, frame_ids in iter_shards(out_dir):
        for i in range(len(names)):
            frame_name = as_str(names[i])
            vec = np.asarray(vectors[i], dtype=np.float32).reshape(-1)
            if vec.shape != (VECTOR_SIZE,):
                raise SystemExit(f"Bad dim {vec.shape} in {path} idx={i}")
            batch.append(
                qmodels.PointStruct(
                    id=point_id(frame_name),
                    vector=vec.tolist(),
                    payload={
                        "frame_name": frame_name,
                        "video_id": as_str(video_ids[i]),
                        "shot_id": int(shot_ids[i]),
                        "frame_id": int(frame_ids[i]),
                    },
                )
            )
            if len(batch) >= args.batch_size:
                flush()
    flush()
    info = client.get_collection(args.collection)
    summary = {
        "collection": args.collection,
        "upserted": upserted,
        "points_in_collection": info.points_count,
        "recreate": args.recreate,
        "out_dir": str(out_dir),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
