"""Shared audit registry and index-removal state for unusable keyframes."""
from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

from backend.core.config import DROPPED_FRAMES_PATH

try:
    import fcntl
except ImportError:  # pragma: no cover - production runs on Linux
    fcntl = None


_lock = threading.RLock()
_cached_mtime_ns: int | None = None
_cached_frames: dict[str, dict[str, Any]] = {}
_Result = TypeVar("_Result")
_INDEX_NAMES = frozenset({"milvus", "qdrant", "meili"})


def _load_locked() -> dict[str, dict[str, Any]]:
    """Refresh the cache when another backend worker has updated the registry."""
    global _cached_mtime_ns, _cached_frames
    try:
        mtime_ns = DROPPED_FRAMES_PATH.stat().st_mtime_ns
    except FileNotFoundError:
        _cached_mtime_ns = None
        _cached_frames = {}
        return _cached_frames

    if _cached_mtime_ns == mtime_ns:
        return _cached_frames

    try:
        payload = json.loads(DROPPED_FRAMES_PATH.read_text(encoding="utf-8"))
        frames = payload.get("frames", {}) if isinstance(payload, dict) else {}
        _cached_frames = {
            name: details for name, details in frames.items()
            if isinstance(name, str) and isinstance(details, dict)
        }
        _cached_mtime_ns = mtime_ns
    except (OSError, json.JSONDecodeError):
        # A bad registry must never make search unavailable.
        _cached_frames = {}
        # Permissions can be repaired without changing mtime, so retry reads.
        _cached_mtime_ns = None
    return _cached_frames


def dropped_frame_names() -> frozenset[str]:
    with _lock:
        return frozenset(_load_locked())


def pending_dropped_frame_names(index_name: str) -> frozenset[str]:
    """Names still needing removal from this index (including legacy entries)."""
    if index_name not in _INDEX_NAMES:
        raise ValueError(f"Unknown index: {index_name}")
    with _lock:
        return frozenset(
            name for name, details in _load_locked().items()
            if index_name not in details.get("removed_from", [])
        )


def _edit_registry(edit: Callable[[dict[str, dict[str, Any]]], _Result]) -> _Result:
    """Apply an edit under a cross-process lock and atomically replace the JSON."""
    global _cached_mtime_ns, _cached_frames
    with _lock:
        DROPPED_FRAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
        lock_path = DROPPED_FRAMES_PATH.with_suffix(DROPPED_FRAMES_PATH.suffix + ".lock")
        with lock_path.open("a+", encoding="utf-8") as lock_file:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                _cached_mtime_ns = None
                try:
                    payload = json.loads(DROPPED_FRAMES_PATH.read_text(encoding="utf-8"))
                except FileNotFoundError:
                    payload = {"frames": {}}
                if not isinstance(payload, dict) or not isinstance(payload.get("frames"), dict):
                    raise ValueError("Invalid dropped-frames registry")
                frames = dict(payload["frames"])
                result = edit(frames)
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=DROPPED_FRAMES_PATH.parent,
                    prefix=f".{DROPPED_FRAMES_PATH.name}.", suffix=".tmp", delete=False,
                ) as temporary:
                    json.dump({"version": 1, "frames": frames}, temporary, ensure_ascii=False, indent=2)
                    temporary.write("\n")
                    os.fchmod(temporary.fileno(), 0o644)
                    temporary_path = Path(temporary.name)
                os.replace(temporary_path, DROPPED_FRAMES_PATH)
                _cached_frames = frames
                _cached_mtime_ns = DROPPED_FRAMES_PATH.stat().st_mtime_ns
                return result
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def record_dropped_frames(
    matches: list[dict[str, Any]],
    *,
    source_frame_name: str,
    threshold: float,
    dropped_by: str | None,
) -> int:
    """Persist matches atomically and return how many frames were newly dropped."""
    now = datetime.now(timezone.utc).isoformat()
    def edit(frames: dict[str, dict[str, Any]]) -> int:
        added = 0
        for match in matches:
            frame_name = match.get("frame_name")
            if not isinstance(frame_name, str) or not frame_name or frame_name in frames:
                continue
            added += 1
            frames[frame_name] = {
                "source_frame_name": source_frame_name,
                "similarity": float(match.get("score", 1.0)),
                "models": list(match.get("models", [])),
                "similarities": dict(match.get("similarities", {})),
                "threshold": threshold,
                "dropped_at": now,
                "dropped_by": dropped_by or "unknown",
                "removed_from": [],
            }
        return added
    return _edit_registry(edit)


def mark_frames_removed(frame_names: set[str], index_name: str) -> None:
    """Mark an index complete only after its delete task has succeeded."""
    if index_name not in _INDEX_NAMES:
        raise ValueError(f"Unknown index: {index_name}")
    def edit(frames: dict[str, dict[str, Any]]) -> None:
        for name in frame_names:
            if name in frames:
                details = dict(frames[name])
                details["removed_from"] = sorted(set(details.get("removed_from", [])) | {index_name})
                frames[name] = details
    _edit_registry(edit)


def filter_dropped_frames(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove dropped leaves recursively while preserving result group structure."""
    dropped = dropped_frame_names()
    if not dropped:
        return results

    def visit(item: dict[str, Any]) -> dict[str, Any] | None:
        frame_name = item.get("frame_name")
        if isinstance(frame_name, str) and frame_name in dropped:
            return None

        result = dict(item)
        has_nested_frames = False
        for key in ("shots", "clusters"):
            children = result.get(key)
            if not isinstance(children, list):
                continue
            has_nested_frames = True
            result[key] = [filtered for child in children if isinstance(child, dict) and (filtered := visit(child))]
            if not result[key]:
                return None

        if isinstance(result.get("frame_inside"), list):
            result["frame_inside"] = [name for name in result["frame_inside"] if name not in dropped]

        if has_nested_frames and isinstance(result.get("best_shot"), dict):
            best_shot = visit(result["best_shot"])
            result["best_shot"] = best_shot or (result.get("shots") or [None])[0]
        return result

    return [filtered for item in results if isinstance(item, dict) and (filtered := visit(item))]
