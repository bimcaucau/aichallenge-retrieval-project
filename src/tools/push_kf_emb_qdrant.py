#!/usr/bin/env python3
"""
Parallel-safe high-performance script to push keyframe embeddings into Qdrant.
Supports loading individual .npy files or .npz shard files from a directory.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple, Dict, Any, Generator, Optional

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

# Deterministic Point ID Namespace
POINT_NS = uuid.UUID("6f67c1e2-0a7d-4c8e-9b31-0c11e20a7d4c")
_DROPPED_STEMS: set[str] = set()


def point_id(frame_name: str) -> str:
    """Generate a deterministic UUID string for a given frame_name."""
    return str(uuid.uuid5(POINT_NS, frame_name))


def parse_frame_metadata(frame_name: str) -> Dict[str, Any]:
    """
    Parse frame_name like 'L21_V001_0001_000000' into video_id, shot_id, frame_id.
    Fallback safely if name structure differs.
    """
    base_name = os.path.splitext(os.path.basename(frame_name))[0]
    parts = base_name.split("_")
    
    video_id = base_name
    shot_id = 1
    frame_id = 0

    if len(parts) >= 4:
        video_id = f"{parts[0]}_{parts[1]}"
        try:
            shot_id = int(parts[2])
        except ValueError:
            shot_id = 1
        try:
            frame_id = int(parts[3])
        except ValueError:
            frame_id = 0
    elif len(parts) >= 2:
        video_id = f"{parts[0]}_{parts[1]}"

    return {
        "frame_name": base_name,
        "video_id": video_id,
        "shot_id": shot_id,
        "frame_id": frame_id,
    }


def as_str(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8")
    return str(val)


def scan_embedding_files(emb_dir: Path) -> Tuple[List[Path], List[Path]]:
    """Find all .npy files and .npz shard files under emb_dir."""
    npy_files = list(emb_dir.rglob("*.npy"))
    npz_files = list(emb_dir.rglob("*.npz"))
    return npy_files, npz_files


def read_single_npy(file_path: Path) -> Optional[qmodels.PointStruct]:
    """Load a single .npy embedding file and create a Qdrant PointStruct."""
    if file_path.stem in _DROPPED_STEMS:
        return None
    try:
        vec = np.load(file_path, allow_pickle=False).astype(np.float32).reshape(-1)
        meta = parse_frame_metadata(file_path.name)
        return qmodels.PointStruct(
            id=point_id(meta["frame_name"]),
            vector=vec.tolist(),
            payload=meta,
        )
    except Exception as e:
        print(f"Error reading {file_path}: {e}", file=sys.stderr)
        return None


def read_npz_shard(file_path: Path) -> List[qmodels.PointStruct]:
    """Load an .npz shard file containing arrays of vectors and metadata."""
    points = []
    try:
        with np.load(file_path, allow_pickle=True) as data:
            vectors = data["vectors"]
            names = data["frame_name"] if "frame_name" in data else data.get("frame_names", [])
            video_ids = data.get("video_id", data.get("video_ids", None))
            shot_ids = data.get("shot_id", data.get("shot_ids", None))
            frame_ids = data.get("frame_id", data.get("frame_ids", None))

            for i in range(len(names)):
                frame_name = as_str(names[i])
                if os.path.splitext(os.path.basename(frame_name))[0] in _DROPPED_STEMS:
                    continue
                vec = np.asarray(vectors[i], dtype=np.float32).reshape(-1)
                
                vid = as_str(video_ids[i]) if video_ids is not None else parse_frame_metadata(frame_name)["video_id"]
                sid = int(shot_ids[i]) if shot_ids is not None else parse_frame_metadata(frame_name)["shot_id"]
                fid = int(frame_ids[i]) if frame_ids is not None else parse_frame_metadata(frame_name)["frame_id"]

                points.append(
                    qmodels.PointStruct(
                        id=point_id(frame_name),
                        vector=vec.tolist(),
                        payload={
                            "frame_name": frame_name,
                            "video_id": vid,
                            "shot_id": sid,
                            "frame_id": fid,
                        },
                    )
                )
    except Exception as e:
        print(f"Error reading shard {file_path}: {e}", file=sys.stderr)
    return points


def chunk_list(items: List[Any], chunk_size: int) -> Generator[List[Any], None, None]:
    for i in range(0, len(items), chunk_size):
        yield items[i : i + chunk_size]


def upsert_batch_worker(
    host: str,
    port: int,
    collection_name: str,
    points_batch: List[qmodels.PointStruct],
) -> int:
    """Thread worker function that creates a fresh client instance to upsert a batch of points."""
    if not points_batch:
        return 0
    client = QdrantClient(host=host, port=port, timeout=120)
    client.upsert(collection_name=collection_name, points=points_batch)
    return len(points_batch)


def process_npy_files_parallel(
    npy_files: List[Path],
    host: str,
    port: int,
    collection_name: str,
    batch_size: int,
    workers: int,
) -> int:
    """Process single .npy files in parallel batches."""
    print(f"Processing {len(npy_files)} .npy files with {workers} worker threads...")
    
    # 1. Read files and form batches
    points_batches: List[List[qmodels.PointStruct]] = []
    current_batch: List[qmodels.PointStruct] = []

    # Fast parallel reading of .npy files
    def load_point(p: Path) -> Optional[qmodels.PointStruct]:
        return read_single_npy(p)

    with ThreadPoolExecutor(max_workers=min(workers * 2, 32)) as io_executor:
        read_futures = [io_executor.submit(load_point, p) for p in npy_files]
        iterator = tqdm(as_completed(read_futures), total=len(read_futures), desc="Loading .npy") if tqdm else as_completed(read_futures)
        
        for future in iterator:
            point = future.result()
            if point is not None:
                current_batch.append(point)
                if len(current_batch) >= batch_size:
                    points_batches.append(current_batch)
                    current_batch = []
        if current_batch:
            points_batches.append(current_batch)

    print(f"Prepared {len(points_batches)} point batches. Pushing to Qdrant...")

    # 2. Parallel upsert into Qdrant
    total_upserted = 0
    with ThreadPoolExecutor(max_workers=workers) as upsert_executor:
        upsert_futures = [
            upsert_executor.submit(upsert_batch_worker, host, port, collection_name, batch)
            for batch in points_batches
        ]
        iterator = tqdm(as_completed(upsert_futures), total=len(upsert_futures), desc="Upserting batches") if tqdm else as_completed(upsert_futures)
        
        for future in iterator:
            count = future.result()
            total_upserted += count

    return total_upserted


def process_npz_shards_parallel(
    npz_files: List[Path],
    host: str,
    port: int,
    collection_name: str,
    batch_size: int,
    workers: int,
) -> int:
    """Process .npz shard files in parallel."""
    print(f"Processing {len(npz_files)} .npz shards with {workers} worker threads...")
    
    total_upserted = 0

    def process_single_shard(shard_path: Path) -> int:
        points = read_npz_shard(shard_path)
        if not points:
            return 0
        client = QdrantClient(host=host, port=port, timeout=120)
        upserted = 0
        for batch in chunk_list(points, batch_size):
            client.upsert(collection_name=collection_name, points=batch)
            upserted += len(batch)
        return upserted

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(process_single_shard, p) for p in npz_files]
        iterator = tqdm(as_completed(futures), total=len(futures), desc="Processing shards") if tqdm else as_completed(futures)
        
        for future in iterator:
            total_upserted += future.result()

    return total_upserted


def main() -> None:
    global _DROPPED_STEMS
    parser = argparse.ArgumentParser(description="Push keyframe embeddings to Qdrant efficiently.")
    parser.add_argument("--emb-dir", required=True, help="Folder containing .npy files or .npz shards")
    parser.add_argument("--collection", default=None, help="Target collection name (auto-inferred from folder if omitted)")
    parser.add_argument("--host", default=os.getenv("QDRANT_HOST", "localhost"), help="Qdrant host")
    parser.add_argument("--port", type=int, default=int(os.getenv("QDRANT_PORT", "6333")), help="Qdrant HTTP port")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size per Qdrant upsert call")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel worker threads")
    args = parser.parse_args()

    registry = Path(os.getenv(
        "DROPPED_FRAMES_PATH",
        Path(__file__).resolve().parents[2] / "storage" / "dropped_frames.json",
    ))
    if registry.exists():
        with registry.open("r", encoding="utf-8") as source:
            _DROPPED_STEMS = {Path(name).stem for name in json.load(source).get("frames", {})}
        print(f"Skipping {len(_DROPPED_STEMS)} dropped frames from {registry}", flush=True)

    emb_dir = Path(args.emb_dir).resolve()
    if not emb_dir.exists():
        print(f"Error: Directory {emb_dir} does not exist.", file=sys.stderr)
        sys.exit(1)

    # Auto-infer collection name if not specified
    collection_name = args.collection
    if not collection_name:
        collection_name = emb_dir.name
    print(f"Target Qdrant Collection: '{collection_name}'", flush=True)

    # Connect to check collection
    client = QdrantClient(host=args.host, port=args.port, timeout=30)
    try:
        info = client.get_collection(collection_name)
        print(f"Collection '{collection_name}' exists (Current points count: {info.points_count})", flush=True)
    except Exception as e:
        print(f"Warning: Could not get collection '{collection_name}' info: {e}", flush=True)
        print("Ensuring collection exists via database/qdrant/initialize.py...", flush=True)
        # Try running initialize module logic or auto-initialize
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        try:
            from database.qdrant.initialize import ensure_collection, COLLECTIONS_CONFIG
            if collection_name in COLLECTIONS_CONFIG:
                ensure_collection(client, collection_name, COLLECTIONS_CONFIG[collection_name])
            else:
                print(f"Error: Collection '{collection_name}' is not defined in COLLECTIONS_CONFIG.", file=sys.stderr, flush=True)
                sys.exit(1)
        except Exception as init_err:
            print(f"Error initializing collection: {init_err}", file=sys.stderr, flush=True)
            sys.exit(1)

    npy_files, npz_files = scan_embedding_files(emb_dir)
    print(f"Found {len(npy_files)} .npy files and {len(npz_files)} .npz shard files in {emb_dir}", flush=True)

    if not npy_files and not npz_files:
        print("No embedding files found. Exiting.")
        sys.exit(0)

    total_upserted = 0
    if npy_files:
        total_upserted += process_npy_files_parallel(
            npy_files=npy_files,
            host=args.host,
            port=args.port,
            collection_name=collection_name,
            batch_size=args.batch_size,
            workers=args.workers,
        )

    if npz_files:
        total_upserted += process_npz_shards_parallel(
            npz_files=npz_files,
            host=args.host,
            port=args.port,
            collection_name=collection_name,
            batch_size=args.batch_size,
            workers=args.workers,
        )

    try:
        final_info = client.get_collection(collection_name)
        total_points = final_info.points_count
    except Exception:
        total_points = "N/A"

    print("\n" + "=" * 50)
    print(f"Finished pushing embeddings for '{collection_name}'")
    print(f"Total points upserted in this run: {total_upserted}")
    print(f"Total points in collection '{collection_name}': {total_points}")
    print("=" * 50)


if __name__ == "__main__":
    main()
