#!/usr/bin/env python3
"""Import per-video BEiT-3 .pt embeddings into the existing Qdrant collection."""

from __future__ import annotations

import argparse
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels


DEFAULT_EMBEDDINGS_DIR = Path(
    "/GuestShare_NAS/WorkingSpace/Personal/nguyenmv/HCMAIC2026/"
    "AICHALLENGE_OPENCUBEE_1/maibel/data/embeddings_beit3_traffic"
)
DEFAULT_HOST = "opencubee2_qdrant"
DEFAULT_PORT = 6343
COLLECTION_NAME = "beit3"
VECTOR_SIZE = 1024
BATCH_SIZE = 256
POINT_NAMESPACE = uuid.UUID("6f67c1e2-0a7d-4c8e-9b31-0c11e20a7d4c")
KEY_PATTERN = re.compile(r"^shot_(\d+)_frame_(\d+)$", re.IGNORECASE)
EXPECTED_PAYLOAD_FIELDS = {"frame_name", "video_id", "shot_id", "frame_id"}


def load_embeddings(path: Path) -> dict[str, Any]:
    """Load a trusted project-produced .pt file, including tensor dictionaries."""
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # Compatibility with older PyTorch releases.
        data = torch.load(path, map_location="cpu")
    if not isinstance(data, dict):
        raise ValueError(f"Expected a key-to-vector dictionary in {path}")
    return data


def metadata_for(video_id: str, key: Any, source: Path) -> tuple[str, dict[str, Any]]:
    if not isinstance(key, str):
        raise ValueError(f"Non-string embedding key in {source}: {key!r}")
    if Path(key).name != key:
        raise ValueError(f"Expected a filename key, got {key!r} in {source}")

    stem = Path(key).stem
    match = KEY_PATTERN.fullmatch(stem)
    if not match:
        raise ValueError(
            f"Unexpected BEiT-3 key {key!r} in {source}; expected "
            "shot_<shot_id>_frame_<frame_id>.webp"
        )

    shot_text, frame_text = match.groups()
    # Preserve the zero-padded source spelling in frame_name, as in existing points.
    frame_name = f"{video_id}_{shot_text}_{frame_text}"
    payload = {
        "frame_name": frame_name,
        "video_id": video_id,
        "shot_id": int(shot_text),
        "frame_id": int(frame_text),
    }
    return frame_name, payload


def vector_for(value: Any, source: Path, key: str) -> list[float]:
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.shape != (VECTOR_SIZE,):
        raise ValueError(
            f"Expected {VECTOR_SIZE}-D vector, got {vector.shape} at {source}:{key}"
        )
    if not np.isfinite(vector).all():
        raise ValueError(f"Non-finite vector value at {source}:{key}")
    return vector.tolist()


def iter_embedding_files(root: Path) -> list[Path]:
    files = sorted(root.glob("*/embeddings_beit3.pt"))
    if not files:
        raise ValueError(f"No */embeddings_beit3.pt files found under {root}")
    return files


def validate_collection(client: QdrantClient) -> int:
    try:
        info = client.get_collection(COLLECTION_NAME)
    except Exception as exc:
        raise RuntimeError(
            f"Qdrant collection {COLLECTION_NAME!r} is missing or unavailable; "
            "this importer will not create or recreate it."
        ) from exc

    vectors = info.config.params.vectors
    size = getattr(vectors, "size", None)
    distance = getattr(vectors, "distance", None)
    distance_value = str(getattr(distance, "value", distance)).lower()
    if size != VECTOR_SIZE or distance_value != "cosine":
        raise RuntimeError(
            f"Collection {COLLECTION_NAME!r} must use a single {VECTOR_SIZE}-D "
            f"Cosine vector; found size={size}, distance={distance_value}."
        )

    indexed_payload_fields = set(info.payload_schema or {})
    missing_indexes = EXPECTED_PAYLOAD_FIELDS - indexed_payload_fields
    if missing_indexes:
        raise RuntimeError(
            "Collection is missing payload indexes for: "
            + ", ".join(sorted(missing_indexes))
        )
    return int(info.points_count or 0)


def scan_sources(files: list[Path]) -> tuple[int, int]:
    """Validate every source point before the first Qdrant write."""
    seen_names: set[str] = set()
    total_points = 0
    for file_index, path in enumerate(files, 1):
        video_id = path.parent.name
        if not video_id:
            raise ValueError(f"Could not derive video_id from {path}")
        data = load_embeddings(path)
        for key, raw_vector in data.items():
            frame_name, _ = metadata_for(video_id, key, path)
            if frame_name in seen_names:
                raise ValueError(f"Duplicate frame_name in source data: {frame_name}")
            seen_names.add(frame_name)
            vector_for(raw_vector, path, key)
            total_points += 1
        if file_index % 25 == 0 or file_index == len(files):
            print(
                f"Validated videos={file_index}/{len(files)} points={total_points}",
                flush=True,
            )
    if total_points == 0:
        raise ValueError("No embedding vectors found in source files")
    return len(files), total_points


def make_points(path: Path) -> Iterator[qmodels.PointStruct]:
    video_id = path.parent.name
    data = load_embeddings(path)
    for key, raw_vector in data.items():
        frame_name, payload = metadata_for(video_id, key, path)
        yield qmodels.PointStruct(
            id=str(uuid.uuid5(POINT_NAMESPACE, frame_name)),
            vector=vector_for(raw_vector, path, key),
            payload=payload,
        )


def push_sources(
    client: QdrantClient,
    files: list[Path],
    batch_size: int,
    retry_count: int,
) -> int:
    batch: list[qmodels.PointStruct] = []
    upserted = 0

    def flush() -> None:
        nonlocal batch, upserted
        if not batch:
            return
        for attempt in range(retry_count):
            try:
                client.upsert(
                    collection_name=COLLECTION_NAME,
                    points=batch,
                    wait=True,
                )
                upserted += len(batch)
                print(f"Upserted points={upserted}", flush=True)
                batch = []
                return
            except Exception:
                if attempt + 1 == retry_count:
                    raise
                delay = min(2 ** attempt, 30)
                print(
                    f"Upsert failed; retry {attempt + 1}/{retry_count - 1} "
                    f"in {delay}s",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(delay)

    for path in files:
        for point in make_points(path):
            batch.append(point)
            if len(batch) >= batch_size:
                flush()
    flush()
    return upserted


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Push traffic BEiT-3 .pt embeddings to Qdrant collection beit3."
    )
    parser.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate source files and collection without writing any points.",
    )
    args = parser.parse_args()

    if args.batch_size < 1 or args.retries < 1:
        parser.error("--batch-size and --retries must be positive")
    root = args.embeddings_dir.resolve()
    if not root.is_dir():
        parser.error(f"Embeddings directory does not exist: {root}")

    files = iter_embedding_files(root)
    client = QdrantClient(host=args.host, port=args.port, timeout=120)
    existing_points = validate_collection(client)
    print(
        f"Qdrant={args.host}:{args.port} collection={COLLECTION_NAME} "
        f"existing_points={existing_points}",
        flush=True,
    )
    video_count, point_count = scan_sources(files)
    print(
        f"Source validated: videos={video_count} points={point_count}; "
        "payload fields=frame_name(str), video_id(str), shot_id(int), frame_id(int)",
        flush=True,
    )
    if args.dry_run:
        print("Dry run complete; no Qdrant points were written.", flush=True)
        return 0

    pushed = push_sources(client, files, args.batch_size, args.retries)
    final_info = client.get_collection(COLLECTION_NAME)
    print(
        f"Import complete: upserted={pushed} "
        f"points_in_collection={final_info.points_count}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
