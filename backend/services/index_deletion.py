"""Remove dropped keyframes from search indexes by their own primary keys."""
from __future__ import annotations

import json
import os
import time
import uuid
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from backend.core.config import MODEL_CONFIGS


# ASR is a scene collection, not a keyframe collection. Scene keyframes are
# still pruned by filter_dropped_frames when scenes are returned to the user.
FRAME_COLLECTIONS = tuple(sorted({
    collection
    for model, config in MODEL_CONFIGS.items() if model != "qwen"
    for collection in (config.get("collection"), config.get("spatial_collection"))
    if collection
}))
_QDRANT_POINT_NAMESPACE = uuid.UUID("6f67c1e2-0a7d-4c8e-9b31-0c11e20a7d4c")


def _chunks(values: list[str], size: int) -> Iterable[list[str]]:
    for offset in range(0, len(values), size):
        yield values[offset:offset + size]


def _name_variants(name: str) -> set[str]:
    stem, extension = os.path.splitext(name)
    return {name, stem} if extension else {name, f"{name}.webp"}


def _matched_names(row: dict[str, Any], requested: set[str]) -> set[str]:
    payload = row.get("other_payload") or {}
    if not isinstance(payload, dict):
        payload = {}
    values = (payload.get("frame_name"), row.get("file_path"))
    matched: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not value:
            continue
        base = os.path.basename(value)
        for candidate in _name_variants(base):
            if candidate in requested:
                matched.add(candidate)
    return matched


def _candidate_filter(names: list[str]) -> str:
    """Use a broad server filter; Python checks exact basenames before delete."""
    variants = sorted({variant for name in names for variant in _name_variants(name)})
    parts = [
        f'other_payload["frame_name"] in {json.dumps(variants, ensure_ascii=False)}',
        f'file_path in {json.dumps(variants, ensure_ascii=False)}',
    ]
    for variant in variants:
        # Legacy rows store an absolute path. LIKE wildcards can also match
        # underscores in a filename, hence the exact check in _matched_names.
        parts.append(f'file_path like {json.dumps("%/" + variant, ensure_ascii=False)}')
    return " or ".join(f"({part})" for part in parts)


def find_milvus_ids(
    client: Any, names: set[str], collection_name: str, *, full_scan: bool = False,
) -> tuple[list[str], set[str]]:
    """Find exact matching IDs, scanning once for bulk backfill."""
    ids: set[str] = set()
    matched_names: set[str] = set()
    if not names:
        return [], set()
    groups = [sorted(names)] if full_scan else list(_chunks(sorted(names), 20))
    for group in groups:
        expression = "" if full_scan else _candidate_filter(group)
        iterator = client.query_iterator(
            collection_name=collection_name,
            filter=expression,
            output_fields=["id", "file_path", "other_payload"],
            batch_size=1000,
        )
        try:
            while batch := iterator.next():
                for row in batch:
                    found = _matched_names(row, names)
                    if found:
                        ids.add(str(row["id"]))
                        matched_names.update(found)
        finally:
            iterator.close()
    return sorted(ids), matched_names


def remove_from_milvus(
    client: Any, names: set[str], *, full_scan: bool = False, execute: bool = False,
) -> dict[str, dict[str, Any]]:
    """Preview or delete IDs in every keyframe collection; safe to retry."""
    # OR-ing many unindexed path predicates makes a small candidate query
    # slower than a single pass through the collection.
    full_scan = full_scan or len(names) > 5
    report: dict[str, dict[str, Any]] = {}
    for collection_name in FRAME_COLLECTIONS:
        if not client.has_collection(collection_name):
            report[collection_name] = {"ids": [], "matched_names": [], "missing_collection": True}
            continue
        client.load_collection(collection_name)
        ids, matched = find_milvus_ids(client, names, collection_name, full_scan=full_scan)
        report[collection_name] = {"ids": ids, "matched_names": sorted(matched)}
        if execute:
            for batch in _chunks(ids, 500):
                client.delete(collection_name=collection_name, ids=batch)
                remaining = client.get(
                    collection_name=collection_name, ids=batch,
                    output_fields=["id"], consistency_level="Strong",
                )
                if remaining:
                    raise RuntimeError(
                        f"{collection_name}: {len(remaining)} IDs remained after deletion"
                    )
    return report


def remove_from_meili(client: Any, names: set[str], *, execute: bool = False) -> dict[str, Any]:
    """Delete per-keyframe OCR documents and wait for Meilisearch to finish."""
    from backend.core.config import OCR_ASR_INDEX_NAME

    ids = sorted({os.path.splitext(name)[0] for name in names})
    if execute:
        index = client.index(OCR_ASR_INDEX_NAME)
        # Each Meilisearch delete task updates the index. Keep this as one
        # task for the current registry instead of rebuilding it 20+ times.
        for batch in _chunks(ids, 20000):
            task = index.delete_documents(batch)
            finished = client.wait_for_task(
                task.task_uid, timeout_in_ms=3600000, interval_in_ms=1000,
            )
            if finished.status != "succeeded":
                raise RuntimeError(f"Meilisearch deletion failed: {finished}")
    return {"index": OCR_ASR_INDEX_NAME, "ids": ids}


def remove_from_qdrant(client: Any, names: set[str], *, execute: bool = False) -> dict[str, Any]:
    """Remove deterministic point IDs without a large payload filter."""
    variants = sorted({variant for name in names for variant in _name_variants(name)})
    possible_ids = sorted(str(uuid.uuid5(_QDRANT_POINT_NAMESPACE, name)) for name in variants)
    collections = {item.name for item in client.get_collections().collections}
    report: dict[str, Any] = {}
    for collection_name in FRAME_COLLECTIONS:
        if collection_name not in collections:
            continue
        existing_ids: list[str] = []
        for batch in _chunks(possible_ids, 500):
            existing = client.retrieve(
                collection_name=collection_name, ids=batch,
                with_payload=False, with_vectors=False,
            )
            existing_ids.extend(str(point.id) for point in existing)
        if execute and existing_ids:
            # A single ID delete per collection avoids repeated segment writes.
            for batch in _chunks(existing_ids, 20000):
                result = client.delete(
                    collection_name=collection_name,
                    points_selector=batch, wait=False,
                )
                if str(result.status).lower().split(".")[-1] not in {"acknowledged", "completed"}:
                    raise RuntimeError(f"Qdrant deletion failed: {result}")
            deadline = time.monotonic() + 3600
            while True:
                remaining = []
                try:
                    for batch in _chunks(existing_ids, 500):
                        remaining = client.retrieve(
                            collection_name=collection_name, ids=batch,
                            with_payload=False, with_vectors=False,
                        )
                        if remaining:
                            break
                except Exception as exc:
                    # A large delete can temporarily hold a segment read lock.
                    # Qdrant may return HTTP 500 for a timed-out retrieve while
                    # its acknowledged delete is still being applied.
                    if "timed out" not in str(exc).lower() or time.monotonic() >= deadline:
                        raise
                    time.sleep(10)
                    continue
                if not remaining:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"{collection_name}: points remained after deletion")
                time.sleep(10)
        report[collection_name] = {"matched_points": len(existing_ids)}
    return report
