#!/usr/bin/env python3
"""Fast parallel push of FG-CLIP2 .npz shards into Milvus."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterator, List

import numpy as np
from pymilvus import DataType, MilvusClient

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

# Same namespace as import_qdrant.py / push_kf_emb_qdrant.py
POINT_NS = uuid.UUID("6f67c1e2-0a7d-4c8e-9b31-0c11e20a7d4c")
VECTOR_SIZE = 1024

DEFAULT_INPUT_DIRS = [
    "/GuestShare_NAS/WorkingSpace/Personal/nguyenmv/HCMAIC2026/AICHALLENGE_OPENCUBEE_2/repo/pad/Opencubee2/storage/fgclip2/outgoing/hcmaic26_kf",
    "/workingspace_aiclub/WorkingSpace/Personal/nguyenmv/Opencubee2_HCMAI25/repo/pad/Opencubee_2/storage/fgclip2/outgoing/beit3_096_filtered",
]


def point_id(frame_name: str) -> str:
    return str(uuid.uuid5(POINT_NS, frame_name))


def as_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def list_shards(input_dirs: List[Path]) -> List[Path]:
    shards: List[Path] = []
    for root in input_dirs:
        if not root.is_dir():
            print(f"warning: input dir not found: {root}", file=sys.stderr)
            continue
        found = sorted(root.glob("worker-*/shards/shard-*.npz"))
        print(f"found {len(found)} shards in {root}")
        shards.extend(found)
    if not shards:
        raise SystemExit("no shards found under input-dir/worker-*/shards/shard-*.npz")
    return shards


def iter_rows(shard_path: Path) -> Iterator[dict[str, Any]]:
    with np.load(shard_path, allow_pickle=True) as data:
        required = ("vectors", "frame_name", "video_id", "shot_id", "frame_id")
        missing = [k for k in required if k not in data.files]
        if missing:
            raise ValueError(f"{shard_path}: missing keys {missing}, got {data.files}")

        vectors = data["vectors"]
        names = data["frame_name"]
        video_ids = data["video_id"]
        shot_ids = data["shot_id"]
        frame_ids = data["frame_id"]

        for i in range(len(names)):
            frame_name = as_str(names[i])
            vec = np.asarray(vectors[i], dtype=np.float32).reshape(-1)
            if vec.shape != (VECTOR_SIZE,):
                raise ValueError(f"bad dim {vec.shape} in {shard_path} idx={i}")
            yield {
                "id": point_id(frame_name),
                "file_path": "",
                "video_id": as_str(video_ids[i]),
                "shot_id": int(shot_ids[i]),
                "frame_id": int(frame_ids[i]),
                "other_payload": {"frame_name": frame_name},
                "vector": vec.tolist(),
            }


def chunk_rows(rows: List[dict[str, Any]], batch_size: int) -> Iterator[List[dict[str, Any]]]:
    for i in range(0, len(rows), batch_size):
        yield rows[i : i + batch_size]


def safe_upsert(client: MilvusClient, collection_name: str, batch: List[dict[str, Any]], max_retries: int = 5) -> int:
    if not batch:
        return 0

    for attempt in range(max_retries):
        try:
            client.upsert(collection_name=collection_name, data=batch)
            return len(batch)
        except Exception as exc:
            err = str(exc)
            print(f"upsert warning attempt {attempt + 1}/{max_retries}: {err}", file=sys.stderr)
            if len(batch) > 50 and (
                "SegmentIDAllocator" in err or "65535" in err or "timeout" in err.lower()
            ):
                half = len(batch) // 2
                time.sleep(2)
                return safe_upsert(client, collection_name, batch[:half], max_retries) + safe_upsert(
                    client, collection_name, batch[half:], max_retries
                )
            if attempt < max_retries - 1:
                time.sleep(3 * (attempt + 1))
            else:
                raise
    return 0


def ensure_collection(client: MilvusClient, collection_name: str, drop_existing: bool) -> None:
    if client.has_collection(collection_name=collection_name):
        if drop_existing:
            print(f"dropping collection {collection_name}")
            client.drop_collection(collection_name=collection_name)
        else:
            print(f"collection {collection_name} already exists")
            return

    print(f"creating collection {collection_name}")
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=150)
    schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=VECTOR_SIZE)
    schema.add_field(field_name="file_path", datatype=DataType.VARCHAR, max_length=2048)
    schema.add_field(field_name="video_id", datatype=DataType.VARCHAR, max_length=256)
    schema.add_field(field_name="shot_id", datatype=DataType.INT64)
    schema.add_field(field_name="frame_id", datatype=DataType.INT64)
    schema.add_field(field_name="other_payload", datatype=DataType.JSON)

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="vector",
        index_type="HNSW",
        metric_type="COSINE",
        params={"M": 16, "efConstruction": 256},
    )
    client.create_collection(
        collection_name=collection_name,
        schema=schema,
        index_params=index_params,
    )


def process_shard(
    shard_path: Path,
    uri: str,
    collection_name: str,
    batch_size: int,
) -> int:
    client = MilvusClient(uri=uri)
    rows = list(iter_rows(shard_path))
    upserted = 0
    for batch in chunk_rows(rows, batch_size):
        upserted += safe_upsert(client, collection_name, batch)
    return upserted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Push FG-CLIP2 npz shards to Milvus.")
    parser.add_argument(
        "--input-dir",
        action="append",
        dest="input_dirs",
        help="Outgoing job dir with worker-*/shards/*.npz (repeatable). Default: hcmaic26_kf + beit3_096_filtered",
    )
    parser.add_argument("--collection", default="fgclip2")
    parser.add_argument("--host", default=os.getenv("MILVUS_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MILVUS_PORT", "19531")))
    parser.add_argument("--batch-size", type=int, default=int(os.getenv("BATCH_SIZE", "2048")))
    parser.add_argument("--workers", type=int, default=int(os.getenv("WORKERS", "8")))
    parser.add_argument(
        "--drop-existing",
        action="store_true",
        help="Drop and recreate the Milvus collection before import.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dirs = [Path(p) for p in (args.input_dirs or DEFAULT_INPUT_DIRS)]
    uri = f"http://{args.host}:{args.port}"
    shards = list_shards(input_dirs)

    print(f"connecting to {uri}")
    client = MilvusClient(uri=uri)
    ensure_collection(client, args.collection, drop_existing=args.drop_existing)

    print(
        f"importing {len(shards)} shards "
        f"(workers={args.workers}, batch_size={args.batch_size})"
    )
    start = time.time()
    total_upserted = 0

    def _run(shard_path: Path) -> int:
        return process_shard(shard_path, uri, args.collection, args.batch_size)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_run, shard): shard for shard in shards}
        iterator = as_completed(futures)
        if tqdm is not None:
            iterator = tqdm(iterator, total=len(futures), desc="shards", unit="shard")
        for future in iterator:
            shard = futures[future]
            try:
                count = future.result()
                total_upserted += count
                if tqdm is None:
                    print(f"done {shard.name}: +{count} (total={total_upserted})", flush=True)
            except Exception as exc:
                raise RuntimeError(f"failed on {shard}: {exc}") from exc

    print("flushing collection...")
    client.flush(args.collection)
    try:
        client.load_collection(args.collection)
    except Exception as exc:
        print(f"load_collection warning: {exc}", file=sys.stderr)

    stats = client.get_collection_stats(args.collection)
    summary = {
        "collection": args.collection,
        "uri": uri,
        "shards": len(shards),
        "upserted_this_run": total_upserted,
        "row_count": stats.get("row_count"),
        "elapsed_sec": round(time.time() - start, 2),
        "input_dirs": [str(p) for p in input_dirs],
        "drop_existing": args.drop_existing,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
