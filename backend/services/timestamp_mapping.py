from __future__ import annotations

import bisect
import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.core.config import BASE_DIR, MAP_TIMESTAMPS_N_DIR

logger = logging.getLogger(__name__)

# Search directories in priority order:
# 1. Configured/env directory (e.g. /GuestShare_NAS/.../map_timestaps_N)
# 2. Subfolder "reorganized" within the map directory
# 3. Local fallback storage/map_timestaps_N
# 4. Project root BASE_DIR (e.g. for development / testing where N003-V003.json is located)
SEARCH_DIRS: List[Path] = [
    MAP_TIMESTAMPS_N_DIR / "reorganized",
    MAP_TIMESTAMPS_N_DIR,
    Path("/GuestShare_NAS/WorkingSpace/Personal/nguyennh/map_timestaps_N/reorganized"),
    Path("/GuestShare_NAS/WorkingSpace/Personal/nguyennh/map_timestaps_N"),
    Path("/GuestShare_NAS/WorkingSpace/Personal/nguyennh/map_timestamps_N/reorganized"),
    Path("/GuestShare_NAS/WorkingSpace/Personal/nguyennh/map_timestamps_N"),
    Path("/mnt/d/workspace/HCMAI26/reorganized_N_mappings"),
    BASE_DIR / "storage" / "reorganized_N_mappings",
    BASE_DIR / "storage" / "map_timestaps_N",
    BASE_DIR / "storage" / "map_timestamps_N",
    BASE_DIR / "map_timestaps_N",
    BASE_DIR,
]

# In-memory cache for parsed video timestamp maps: video_id -> dict[frame_id (int), timestamp_ms (int)]
_TIMESTAMP_MAP_CACHE: Dict[str, Dict[int, int]] = {}
# In-memory cache for video metadata: video_id -> dict (summary, fps, duration, etc.)
_METADATA_CACHE: Dict[str, Dict[str, Any]] = {}
_MAX_CACHED_VIDEOS = 256


import re

def is_n_video(video_id: Optional[str]) -> bool:
    """Return True if the video id represents an N video (starts with 'N' or 'n')."""
    if not video_id:
        return False
    vid = str(video_id).strip()
    return vid.upper().startswith("N")


def normalize_video_id(video_id: str) -> str:
    """
    Normalizes video ID.
    For N videos, always formats with '-' instead of '_' (e.g. N003-V003).
    Other videos (e.g. L01_V001) retain their standard underscore format.
    """
    if not video_id:
        return ""
    vid = str(video_id).strip()
    if is_n_video(vid):
        return re.sub(r"^([Nn]\d+)[_]([Vv]\d+)", r"\1-\2", vid)
    return vid


def resolve_timestamp_file(video_id: str) -> Optional[Path]:
    """
    Search for the mapping JSON file corresponding to video_id.
    Tries variants like N003-V003.json, N003_V003.json, uppercase, etc.
    """
    if not video_id:
        return None

    vid_clean = str(video_id).strip()
    norm_vid = normalize_video_id(vid_clean)
    candidates = [
        f"{norm_vid}.json",
        f"{norm_vid.upper()}.json",
        f"{vid_clean}.json",
        f"{vid_clean.replace('_', '-')}.json",
        f"{vid_clean.replace('-', '_')}.json",
        f"{vid_clean.upper()}.json",
    ]
    # Deduplicate while preserving order
    seen = set()
    unique_candidates = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique_candidates.append(c)

    for directory in SEARCH_DIRS:
        if not directory.exists():
            continue
        for candidate in unique_candidates:
            target = directory / candidate
            if target.is_file():
                return target.resolve()

    return None


def parse_timestamp_data(data: Any) -> Dict[int, int]:
    """
    Parse timestamp data from raw JSON content.
    Supports:
    1. Original detailed format:
       {"frames": {"0": {"timestamp_ms": 200.0, "timestamp": 0.2, ...}, "1": ...}}
    2. Reorganized dict format:
       {"0": 200, "1": 239, ...}
    3. Reorganized list format:
       [200, 239, 279, ...]
    """
    mapping: Dict[int, int] = {}

    if isinstance(data, dict):
        if "frames" in data and isinstance(data["frames"], dict):
            for k, v in data["frames"].items():
                try:
                    fid = int(k)
                    if isinstance(v, dict):
                        ts_ms = v.get("timestamp_ms")
                        if ts_ms is None and "timestamp" in v:
                            ts_ms = float(v["timestamp"]) * 1000.0
                    elif isinstance(v, (list, tuple)) and v:
                        ts_ms = float(v[0]) * 1000.0
                    else:
                        ts_ms = float(v)
                    if ts_ms is not None:
                        mapping[fid] = int(round(ts_ms))
                except (ValueError, TypeError):
                    continue
        else:
            for k, v in data.items():
                try:
                    fid = int(k)
                    if isinstance(v, dict):
                        ts_ms = v.get("timestamp_ms", v.get("timestamp", 0) * 1000.0)
                    elif isinstance(v, (list, tuple)) and v:
                        ts_ms = float(v[0]) * 1000.0
                    else:
                        ts_ms = float(v)
                    mapping[fid] = int(round(ts_ms))
                except (ValueError, TypeError):
                    continue
    elif isinstance(data, list):
        for fid, v in enumerate(data):
            try:
                if isinstance(v, dict):
                    ts_ms = v.get("timestamp_ms", v.get("timestamp", 0) * 1000.0)
                else:
                    ts_ms = float(v)
                mapping[fid] = int(round(ts_ms))
            except (ValueError, TypeError):
                continue

    return mapping


def get_video_timestamp_mapping(video_id: str) -> Optional[Dict[int, int]]:
    """
    Load and cache the frame_id -> timestamp_ms mapping for a video.
    """
    key = str(video_id).strip().upper()
    if key in _TIMESTAMP_MAP_CACHE:
        return _TIMESTAMP_MAP_CACHE[key]

    file_path = resolve_timestamp_file(video_id)
    if not file_path:
        return None

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        mapping = parse_timestamp_data(raw_data)
        if mapping:
            if len(_TIMESTAMP_MAP_CACHE) >= _MAX_CACHED_VIDEOS:
                # Evict oldest entry
                oldest_key = next(iter(_TIMESTAMP_MAP_CACHE))
                _TIMESTAMP_MAP_CACHE.pop(oldest_key, None)
                _METADATA_CACHE.pop(oldest_key, None)

            _TIMESTAMP_MAP_CACHE[key] = mapping

            # Store summary metadata if present in original json
            if isinstance(raw_data, dict) and "summary" in raw_data:
                _METADATA_CACHE[key] = raw_data.get("summary", {})

            return mapping
    except Exception as exc:
        logger.warning("Failed to load timestamp mapping from %s: %s", file_path, exc)

    return None


def get_video_summary_metadata(video_id: str) -> Optional[Dict[str, Any]]:
    """Return summary metadata for N video if cached or available from file."""
    key = str(video_id).strip().upper()
    if key in _METADATA_CACHE:
        return _METADATA_CACHE[key]
    # Trigger mapping load which also extracts summary
    get_video_timestamp_mapping(video_id)
    return _METADATA_CACHE.get(key)


def resolve_frame_timestamp(
    mapping: Dict[int, int],
    frame_id: int,
    fallback_fps: float = 25.0,
) -> int:
    """
    Given a loaded timestamp mapping and a target frame_id, returns timestamp in ms.
    If the exact frame_id exists in the mapping, returns it directly O(1).
    Otherwise, performs interpolation between the nearest surrounding frames.
    """
    if frame_id in mapping:
        return mapping[frame_id]

    sorted_keys = sorted(mapping.keys())
    if not sorted_keys:
        return int(round((frame_id / fallback_fps) * 1000))

    first_key = sorted_keys[0]
    last_key = sorted_keys[-1]

    if frame_id <= first_key:
        return mapping[first_key]
    if frame_id >= last_key:
        delta = frame_id - last_key
        return mapping[last_key] + int(round((delta / fallback_fps) * 1000))

    # Binary search for interval
    pos = bisect.bisect_right(sorted_keys, frame_id)
    lower_k = sorted_keys[pos - 1]
    upper_k = sorted_keys[pos]

    lower_ts = mapping[lower_k]
    upper_ts = mapping[upper_k]

    # Linear interpolation
    ratio = (frame_id - lower_k) / (upper_k - lower_k)
    return int(round(lower_ts + ratio * (upper_ts - lower_ts)))


def get_frame_timestamp_ms(
    video_id: str,
    frame_id: int,
    fallback_fps: float = 25.0,
) -> Dict[str, Any]:
    """
    Retrieve timestamp in milliseconds for a video frame.
    For N videos (starts with 'N'), searches the timestamp JSON mapping.
    For other videos, falls back to frame_id / fps * 1000.
    """
    n_video = is_n_video(video_id)
    norm_vid = normalize_video_id(video_id) if n_video else video_id
    if n_video:
        mapping = get_video_timestamp_mapping(norm_vid)
        if mapping:
            ts_ms = resolve_frame_timestamp(mapping, frame_id, fallback_fps)
            return {
                "video_id": norm_vid,
                "frame_id": frame_id,
                "timestamp_ms": ts_ms,
                "is_n_video": True,
                "mapped": True,
            }

    # Standard CFR calculation
    ts_ms = int(round((frame_id / fallback_fps) * 1000))
    return {
        "video_id": norm_vid,
        "frame_id": frame_id,
        "timestamp_ms": ts_ms,
        "is_n_video": n_video,
        "mapped": False,
    }


def get_frame_timestamps_batch(
    video_id: str,
    frame_ids: List[int],
    fallback_fps: float = 25.0,
) -> Dict[str, Any]:
    """
    Batch retrieve timestamps for multiple frame IDs in a video.
    """
    n_video = is_n_video(video_id)
    norm_vid = normalize_video_id(video_id) if n_video else video_id
    mapping = get_video_timestamp_mapping(norm_vid) if n_video else None
    results: Dict[str, int] = {}

    for fid in frame_ids:
        if mapping:
            results[str(fid)] = resolve_frame_timestamp(mapping, fid, fallback_fps)
        else:
            results[str(fid)] = int(round((fid / fallback_fps) * 1000))

    return {
        "video_id": norm_vid,
        "is_n_video": n_video,
        "mapped": mapping is not None,
        "timestamps": results,
    }


def clear_timestamp_cache():
    """Clear in-memory caches."""
    _TIMESTAMP_MAP_CACHE.clear()
    _METADATA_CACHE.clear()
