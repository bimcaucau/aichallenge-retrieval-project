"""Frame-level scope filtering, before grouping and pagination."""
import math
import re


def filter_search_scope(results, scope, fps_mapping):
    excluded = set(scope.excluded_video_ids)
    allowed = set(getattr(scope, "video_ids", None) or [])

    def visit(item):
        video = item.get("video_id")
        match = re.search(r"([^/]+)_\d+_(\d+)\.[^.]+$", item.get("frame_name") or "")
        if match:
            video = match[1]
        if video in excluded or (video and allowed and video not in allowed):
            return None
        item = dict(item)
        nested = False
        for key in ("shots", "clusters"):
            if key in item:
                nested = True
                item[key] = [child for row in item[key] if (child := visit(row)) is not None]
                if not item[key]:
                    return None
        if nested:
            if "best_shot" in item and item.get("shots"):
                item["best_shot"] = item["shots"][0]
            return item
        if scope.time_ranges:
            fps = fps_mapping.get(video)
            frame = int(match[2]) if match else item.get("frame_id")
            if not fps or frame is None:
                return None
            seconds = float(frame) / fps
            if not math.isfinite(seconds) or not any(r.start <= seconds <= r.end for r in scope.time_ranges):
                return None
            item["time_seconds"] = seconds
        return item

    return [item for row in results if (item := visit(row)) is not None]


def time_range_candidates(scope, video_frames, fps_mapping):
    """Restrict retrieval by canonical keyframe names, before top-k truncation."""
    if not scope.time_ranges:
        return scope.candidate_frame_names
    allowed = set(getattr(scope, 'specified_videos', None) or scope.video_ids or [])
    excluded = set(scope.excluded_video_ids)
    candidates = set(scope.candidate_frame_names) if scope.candidate_frame_names is not None else None
    selected = []
    for video, frames in video_frames.items():
        fps = fps_mapping.get(video)
        if not fps or video in excluded or (allowed and video not in allowed):
            continue
        for name in frames:
            if candidates is not None and name not in candidates:
                continue
            try:
                seconds = int(name.rsplit('_', 1)[1].split('.')[0]) / fps
            except (ValueError, IndexError, TypeError):
                continue
            if any(r.start <= seconds <= r.end for r in scope.time_ranges):
                selected.append(name)
    return selected
