from __future__ import annotations

import asyncio
from functools import lru_cache
import math
import mimetypes
import shutil
import uuid
from pathlib import Path
from urllib.parse import urlparse
from typing import Optional, Any, Dict

from fastapi import APIRouter, File, HTTPException, UploadFile, Body
from fastapi.responses import FileResponse, RedirectResponse, Response
from pydantic import BaseModel
import json
import glob
import os
import requests

class TemporalFrameRequest(BaseModel):
    base_frame_name: str
    mode: str = "all"  # "all" or "shot"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = PROJECT_ROOT.parent

IMAGE_BASE_PATH = os.getenv("IMAGE_BASE_PATH", "/GuestShare_NAS/WorkingSpace/Personal/nguyenmv/HCMAIC2026/AICHALLENGE_OPENCUBEE_2/results/keyframes_latest/")
CONTEXT_FRAME_RADIUS = 20
WORD_LEVEL_DIR = BASE_DIR / "storage" / "asr" / "word_level"
# The word-level transcripts are the verbatim ASR source used for subtitles.
# Keep the data outside the repository and allow deployments to provide it via
# a read-only mount instead of duplicating hundreds of JSON files into storage.
ASR_WORD_LEVEL_DIR = Path(os.getenv(
    "ASR_WORD_LEVEL_DIR",
    str(BASE_DIR.parents[2] / "results" / "asr" / "word_level_fix"),
))
FPS_MAPPING_PATH = BASE_DIR / "storage" / "fps_mapping.json"
VIDEO_FRAME_MAPPING_PATH = BASE_DIR / "storage" / "video_frame_mapping.json"

from backend.core import runtime
from backend.core.config import AUDIO_DIR, LAN_VIDEO_DIR, LAN_VIDEO_IP, LAN_VIDEO_PORT, MODEL_CONFIGS, OCR_ASR_INDEX_NAME, TEMP_UPLOAD_DIR
from backend.services.media import probe_video_info, render_video_thumbnail, resolve_video_path, resolve_keyframe_path_sync
from backend.services.timestamp_mapping import (
    get_frame_timestamp_ms,
    get_frame_timestamps_batch,
    get_video_summary_metadata,
    is_n_video,
)

router = APIRouter()


@lru_cache(maxsize=1)
def load_fps_mapping() -> dict[str, float]:
    with FPS_MAPPING_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)
    return {
        video_id: float(fps)
        for video_id, fps in data.items()
        if isinstance(video_id, str)
        and isinstance(fps, (int, float))
        and math.isfinite(float(fps))
        and float(fps) > 0
    }


@lru_cache(maxsize=1)
def load_video_frame_mapping() -> dict[str, list[str]]:
    with VIDEO_FRAME_MAPPING_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError("Video frame mapping must be a JSON object")
    return data


@lru_cache(maxsize=4)
def load_word_timeline(video_id: str) -> tuple[float, list[dict]]:
    fps = load_fps_mapping().get(video_id)
    if fps is None:
        raise ValueError(f"Missing FPS for video {video_id}")

    transcription_path = WORD_LEVEL_DIR / f"{video_id}.json"
    with transcription_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError("Word-level transcription must be a JSON array")

    words = []
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("word"), str):
            continue
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < start:
            continue
        words.append({
            "word": item["word"],
            "start": start,
            "end": end,
            "start_frame_id": int(start * fps + 0.5),
            "end_frame_id": int(end * fps + 0.5),
        })
    return fps, words


def validate_video_id(video_id: str) -> None:
    safe_video_id = os.path.basename(video_id)
    if safe_video_id != video_id or not all(
        character.isalnum() or character in {"_", "-"}
        for character in video_id
    ):
        raise HTTPException(status_code=400, detail="Invalid video ID")


def format_webvtt_timestamp(seconds: float) -> str:
    """Format a non-negative seconds value as a WebVTT timestamp."""
    total_milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"


def build_webvtt(words: list[dict]) -> str:
    """Turn timestamped ASR words into readable, time-synchronised VTT cues.

    Words are never rewritten. They are only grouped into short cues so the
    native video subtitle renderer remains readable rather than flashing once
    for every word.
    """
    cues: list[tuple[float, float, str]] = []
    cue_words: list[str] = []
    cue_start: float | None = None
    cue_end: float | None = None

    def flush() -> None:
        nonlocal cue_words, cue_start, cue_end
        if cue_words and cue_start is not None and cue_end is not None:
            text = " ".join(cue_words)
            for punctuation in (".", ",", "!", "?", ";", ":"):
                text = text.replace(f" {punctuation}", punctuation)
            cues.append((cue_start, max(cue_start + 0.001, cue_end), text))
        cue_words = []
        cue_start = None
        cue_end = None

    for item in words:
        if not isinstance(item, dict) or not isinstance(item.get("word"), str):
            continue
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue
        text = item["word"].strip()
        if not text or not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < start:
            continue

        prospective_text = " ".join([*cue_words, text])
        has_gap = cue_end is not None and start - cue_end > 0.7
        is_too_long = (
            cue_start is not None
            and (end - cue_start > 4.5 or len(cue_words) >= 14 or len(prospective_text) > 84)
        )
        if cue_words and (has_gap or is_too_long):
            flush()

        if cue_start is None:
            cue_start = start
        cue_words.append(text)
        cue_end = end

        # Prefer natural breaks once the cue has enough text to be readable.
        if text.endswith((".", "?", "!", ",", ";", ":")) and len(cue_words) >= 5:
            flush()

    flush()

    body = ["WEBVTT", ""]
    for index, (start, end, text) in enumerate(cues, start=1):
        body.extend([
            str(index),
            f"{format_webvtt_timestamp(start)} --> {format_webvtt_timestamp(end)}",
            text,
            "",
        ])
    return "\n".join(body)


@lru_cache(maxsize=128)
def load_webvtt(video_id: str) -> str:
    transcript_path = ASR_WORD_LEVEL_DIR / f"{video_id}.json"
    if not transcript_path.is_file():
        raise FileNotFoundError(transcript_path)
    with transcript_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError("Word-level transcription must be a JSON array")
    return build_webvtt(data)


def select_surrounding_keyframes(candidates, target_frame: int):
    """Return up to 20 keyframes before and 20 after a dynamic video frame.

    This is retained as a legacy fallback for deployments without the
    video-frame mapping.  Normal context requests use
    ``select_surrounding_shots`` below so a long shot cannot fill the panel
    with near-identical keyframes.
    """
    ordered = sorted(candidates, key=lambda candidate: candidate[0])
    before = [candidate for candidate in ordered if candidate[0] < target_frame][-CONTEXT_FRAME_RADIUS:]
    after = [candidate for candidate in ordered if candidate[0] >= target_frame][:CONTEXT_FRAME_RADIUS]
    selected = before + after

    # At the start/end of a video, fill the missing side with the closest
    # remaining keyframes so the user still gets up to 40 context keyframes.
    target_count = min(CONTEXT_FRAME_RADIUS * 2, len(ordered))
    if len(selected) < target_count:
        selected_names = {name for _, name in selected}
        remaining = [candidate for candidate in ordered if candidate[1] not in selected_names]
        selected.extend(sorted(remaining, key=lambda candidate: abs(candidate[0] - target_frame))[:target_count - len(selected)])

    return [name for _, name in sorted(selected, key=lambda candidate: candidate[0])]


def parse_mapped_keyframe(frame_name: str):
    """Return ``(frame_id, shot_id, frame_name)`` for a mapped keyframe.

    Keyframes follow ``<collection>_<video>_<shot>_<frame>.webp``.  The shot
    portion is intentionally kept as part of the ID: if a visually similar
    scene returns later in the video it has a new shot ID and must remain in
    the storyboard.
    """
    name = os.path.basename(frame_name)
    stem = os.path.splitext(name)[0]
    parts = stem.split("_")
    if len(parts) < 4:
        return None
    try:
        frame_id = int(parts[-1])
    except ValueError:
        return None
    return frame_id, "_".join(parts[:-1]), name


def select_surrounding_shots(frame_names, base_name: str, target_frame: int):
    """Build a chronological, shot-level storyboard around a target frame.

    First take the normal local window (up to 20 keyframes before and 20 from
    the target onwards).  Only then collapse consecutive keyframes in the
    same shot.  If that leaves fewer than 40 cards, expand with the nearest
    adjacent shots until the panel is full.  This preserves every scene in the
    initial local window without filling the remaining space with duplicates.
    """
    parsed_frames = [parsed for name in frame_names if (parsed := parse_mapped_keyframe(name))]
    if not parsed_frames:
        return None

    parsed_frames.sort(key=lambda item: item[0])
    local_frame_names = set(select_surrounding_keyframes(
        [(frame_id, frame_name) for frame_id, _, frame_name in parsed_frames],
        target_frame,
    ))
    shots = []
    for frame_id, shot_id, frame_name in parsed_frames:
        if not shots or shots[-1]["shot_id"] != shot_id:
            shots.append({"shot_id": shot_id, "frames": []})
        shots[-1]["frames"].append((frame_id, frame_name))

    normalized_base_name = os.path.basename(base_name)
    center_index = next(
        (
            index
            for index, shot in enumerate(shots)
            if any(frame_name == normalized_base_name for _, frame_name in shot["frames"])
        ),
        None,
    )
    if center_index is None:
        # Video-preview frames are dynamic and have no keyframe entry.  Pick
        # the shot containing their timestamp, or the closest end shot.
        center_index = next(
            (
                index
                for index, shot in enumerate(shots)
                if target_frame <= shot["frames"][-1][0]
            ),
            len(shots) - 1,
        )

    local_shot_indices = [
        index
        for index, shot in enumerate(shots)
        if any(frame_name in local_frame_names for _, frame_name in shot["frames"])
    ]
    if not local_shot_indices:
        return None

    # Keep every shot seen in the 40-keyframe local window, then extend its
    # contiguous range with whichever adjacent shot is temporally closer to
    # the target.  A returned scene remains a separate shot and is retained.
    start = min(local_shot_indices)
    end = max(local_shot_indices) + 1
    target_count = min(CONTEXT_FRAME_RADIUS * 2, len(shots))
    while end - start < target_count and (start > 0 or end < len(shots)):
        left_distance = (
            target_frame - shots[start - 1]["frames"][-1][0]
            if start > 0
            else math.inf
        )
        right_distance = (
            shots[end]["frames"][0][0] - target_frame
            if end < len(shots)
            else math.inf
        )
        if left_distance <= right_distance:
            start -= 1
        else:
            end += 1

    selected = []
    for index in range(start, end):
        shot = shots[index]
        frames = shot["frames"]
        if index == center_index:
            original = next(
                (frame_name for _, frame_name in frames if frame_name == normalized_base_name),
                None,
            )
            if original:
                selected.append(original)
                continue
        # The closest keyframe to the target is deterministic: the last frame
        # for a preceding shot and the first frame for a following shot.
        _, representative = min(frames, key=lambda item: abs(item[0] - target_frame))
        selected.append(representative)
    return selected

@router.get("/models_status")
async def get_models_status():
    status = {}
    for name, config in MODEL_CONFIGS.items():
        url = config["worker_url"]
        parsed = urlparse(url)
        host = parsed.hostname
        port = parsed.port or 80
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port), timeout=1.0
            )
            writer.close()
            await writer.wait_closed()
            status[name] = True
        except Exception:
            status[name] = False
    return status

from fastapi import APIRouter, File, HTTPException, UploadFile, Body, Header

# --- Endpoint API tìm kiếm chính (Đơn tầng) ---
@router.get("/videos/{video_id}")
async def get_video(
    video_id: str,
    x_accel_supported: Optional[str] = Header(None, alias="X-Accel-Supported"),
):
    try:
        video_path = resolve_video_path(video_id)
    except HTTPException:
        if LAN_VIDEO_IP and LAN_VIDEO_PORT:
            vid_filename = video_id if video_id.endswith(".mp4") else f"{video_id}.mp4"
            prefix = video_id.split("_")[0] if "_" in video_id else ""
            dir_part = f"/{LAN_VIDEO_DIR}" if LAN_VIDEO_DIR else ""
            lan_url = (
                f"http://{LAN_VIDEO_IP}:{LAN_VIDEO_PORT}{dir_part}/{prefix}/{vid_filename}"
                if prefix
                else f"http://{LAN_VIDEO_IP}:{LAN_VIDEO_PORT}{dir_part}/{vid_filename}"
            )
            return RedirectResponse(url=lan_url, status_code=307)
        raise

    media_type = mimetypes.guess_type(video_path.name)[0] or "video/mp4"

    # Offload directly to Nginx kernel-level sendfile if running behind reverse proxy
    if x_accel_supported == "1" or os.getenv("FORCE_X_ACCEL", "0") == "1":
        return Response(
            content=b"",
            media_type=media_type,
            headers={
                "X-Accel-Redirect": f"/_internal_fs{video_path.resolve()}",
                "Content-Type": media_type,
                "Accept-Ranges": "bytes",
                "Cache-Control": "public, max-age=31536000, immutable",
            },
        )

    return FileResponse(
        video_path,
        media_type=media_type,
        filename=video_path.name,
        headers={"Cache-Control": "public, max-age=31536000"},
    )


@router.get("/video_info/{video_id}")
async def get_video_info(video_id: str):
    try:
        video_path = resolve_video_path(video_id)
        info = probe_video_info(video_path)
        filename = video_path.name
    except HTTPException:
        info = {"fps": 0, "frame_count": 0, "duration": 0}
        filename = f"{video_id}.mp4"

    # Fallback FPS from storage/fps_mapping.json if probing yields default or 0
    mapped_fps = load_fps_mapping().get(video_id)
    if mapped_fps and mapped_fps > 0:
        info["fps"] = mapped_fps

    if info["fps"] <= 0:
        info["fps"] = 25.0

    # If N video and probing yielded 0 duration/frames, check summary metadata from timestamp mapping
    if is_n_video(video_id) and (info["duration"] <= 0 or info["frame_count"] <= 0):
        summary = get_video_summary_metadata(video_id)
        if summary:
            if info["duration"] <= 0 and "duration_sec" in summary:
                info["duration"] = float(summary["duration_sec"])
            if info["frame_count"] <= 0 and "total_frames" in summary:
                info["frame_count"] = int(summary["total_frames"])
            if info["fps"] == 25.0 and "avg_fps" in summary:
                info["fps"] = float(summary["avg_fps"])

    return {
        "video_id": video_id,
        "filename": filename,
        "fps": info["fps"],
        "frame_count": info["frame_count"],
        "duration": info["duration"],
        "is_n_video": is_n_video(video_id),
    }


@router.get("/video_timestamp/{video_id}/{frame_id}")
async def get_video_frame_timestamp(video_id: str, frame_id: int):
    """
    Get the exact timestamp in milliseconds for a video frame.
    For N videos, looks up the corresponding JSON file in map_timestaps_N.
    """
    mapped_fps = load_fps_mapping().get(video_id, 25.0)
    result = await asyncio.to_thread(get_frame_timestamp_ms, video_id, frame_id, mapped_fps)
    return result


@router.post("/video_timestamps")
async def get_video_frame_timestamps_batch_endpoint(payload: Dict[str, Any] = Body(...)):
    """
    Batch retrieve timestamps in milliseconds for multiple frame IDs in a video.
    """
    video_id = payload.get("video_id", "")
    frame_ids = payload.get("frame_ids", [])
    if not video_id or not isinstance(frame_ids, list):
        raise HTTPException(status_code=400, detail="video_id and frame_ids (list) are required")
    mapped_fps = load_fps_mapping().get(video_id, 25.0)
    result = await asyncio.to_thread(get_frame_timestamps_batch, video_id, frame_ids, mapped_fps)
    return result


@router.get("/video_subtitles/{video_id}.vtt")
async def get_video_subtitles(video_id: str):
    """Serve the exact word-level ASR as browser-native WebVTT subtitles."""
    validate_video_id(video_id)
    try:
        subtitle = await asyncio.to_thread(load_webvtt, video_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Subtitle not found for video {video_id}") from exc
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail=f"Could not build subtitle for video {video_id}") from exc

    return Response(
        content=subtitle,
        media_type="text/vtt",
        headers={"Cache-Control": "public, max-age=86400"},
    )

@router.get("/video_thumbnail/{video_id}")
async def get_video_thumbnail(video_id: str, frame: int = 0, width: int = 160):
    video_path = resolve_video_path(video_id)
    safe_frame = max(frame, 0)
    safe_width = min(max(width, 80), 480)

    try:
        image = await asyncio.to_thread(
            render_video_thumbnail,
            str(video_path),
            safe_frame,
            safe_width,
        )
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return Response(
        content=image,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )

# --- Endpoint Phục vụ Keyframes Phân đoạn và Vạn năng ---
@router.get("/keyframes/{frame_name}")
async def get_keyframe(
    frame_name: str,
    x_accel_supported: Optional[str] = Header(None, alias="X-Accel-Supported"),
):
    target_path = resolve_keyframe_path_sync(frame_name)
    if not target_path:
        raise HTTPException(status_code=404, detail=f"Keyframe {frame_name} not found")

    media_type = mimetypes.guess_type(target_path.name)[0] or "image/jpeg"
    if x_accel_supported == "1" or os.getenv("FORCE_X_ACCEL", "0") == "1":
        return Response(
            content=b"",
            media_type=media_type,
            headers={
                "X-Accel-Redirect": f"/_internal_fs{target_path.resolve()}",
                "Content-Type": media_type,
                "Cache-Control": "public, max-age=31536000, immutable",
            },
        )

    return FileResponse(
        target_path,
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=31536000"},
    )

@router.get("/image/{video_id}/{frame_id}")
async def get_image(
    video_id: str,
    frame_id: str,
    x_accel_supported: Optional[str] = Header(None, alias="X-Accel-Supported"),
):
    # DRES format expects something like K01_V001_0001/000000
    frame_name = f"{video_id}_{frame_id}.webp"
    target_path = resolve_keyframe_path_sync(frame_name)
    if not target_path:
        target_path = resolve_keyframe_path_sync(f"{video_id}_{frame_id}")

    if not target_path:
        raise HTTPException(status_code=404, detail=f"Image {video_id}/{frame_id} not found")

    media_type = mimetypes.guess_type(target_path.name)[0] or "image/webp"
    if x_accel_supported == "1" or os.getenv("FORCE_X_ACCEL", "0") == "1":
        return Response(
            content=b"",
            media_type=media_type,
            headers={
                "X-Accel-Redirect": f"/_internal_fs{target_path.resolve()}",
                "Content-Type": media_type,
                "Cache-Control": "public, max-age=31536000, immutable",
            },
        )

    return FileResponse(
        target_path,
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=31536000"},
    )

@router.post("/check_temporal_frames")
async def check_temporal_frames(request: TemporalFrameRequest):
    base_name = os.path.basename(request.base_frame_name)
    parts = base_name.split("_")
    video_id = "_".join(parts[:2]) if len(parts) >= 3 else None
    try:
        target_frame = int(os.path.splitext(parts[-1])[0]) if video_id else None
    except ValueError:
        target_frame = None

    # Prefer the complete video timeline over the old frame_context cache.
    # The old cache is a raw keyframe window, which can hide an intervening
    # shot behind many nearly identical frames from its neighbours.
    if video_id and target_frame is not None:
        frame_names = runtime.video_frame_mapping.get(video_id)
        if frame_names is None:
            try:
                frame_mapping = await asyncio.to_thread(load_video_frame_mapping)
                frame_names = frame_mapping.get(video_id)
            except (OSError, ValueError):
                frame_names = None
        if frame_names:
            if request.mode == "shot":
                shot_context = select_surrounding_shots(frame_names, base_name, target_frame)
                if shot_context:
                    return shot_context
            else:
                parsed_frames = [parsed for name in frame_names if (parsed := parse_mapped_keyframe(name))]
                candidates = [(f[0], f[2]) for f in parsed_frames]
                all_context = select_surrounding_keyframes(candidates, target_frame)
                if all_context:
                    return all_context

    from backend.core.runtime import frame_context_cache
    if frame_context_cache and base_name in frame_context_cache:
        return frame_context_cache[base_name]

    DB_PATH = str(BASE_DIR.parent / "results" / "frame_context.sqlite")
    
    if os.path.exists(DB_PATH):
        try:
            import sqlite3
            def query_db():
                conn = sqlite3.connect(DB_PATH)
                cursor = conn.cursor()
                cursor.execute("SELECT context_list FROM neighbors WHERE frame_name = ?", (base_name,))
                row = cursor.fetchone()
                conn.close()
                if row:
                    return json.loads(row[0])
                return None
                
            neighbors = await asyncio.to_thread(query_db)
            if neighbors:
                return neighbors

            # Dynamic frames from Video Preview are not stored in the context
            # table. Resolve their 40 neighboring keyframes from the same video.
            if video_id and target_frame is not None:
                def query_nearest_context():
                    conn = sqlite3.connect(DB_PATH)
                    cursor = conn.cursor()
                    cursor.execute(
                        "SELECT frame_name FROM neighbors WHERE frame_name GLOB ?",
                        (f"{video_id}_*.webp",),
                    )
                    candidates = []
                    for (frame_name,) in cursor:
                        try:
                            indexed_frame = int(os.path.splitext(frame_name)[0].rsplit("_", 1)[-1])
                        except ValueError:
                            continue
                        candidates.append((indexed_frame, frame_name))
                    conn.close()
                    return select_surrounding_keyframes(candidates, target_frame) if candidates else None

                neighbors = await asyncio.to_thread(query_nearest_context)
                if neighbors:
                    return neighbors
        except Exception as e:
            print(f"Error querying SQLite frame context cache: {e}")
    # Fallback to globbing logic similar to keyframe_neighbor.py if cache misses or doesn't exist
    if video_id and target_frame is not None:
        try:
            # A dynamic frame from Video Preview does not exist as a keyframe.
            # Its name has the form <collection>_<video>_<frame_id>.webp. A
            # persisted keyframe includes an extra shot segment before the
            # frame number, but the first two segments are the stable video ID.
            pattern = os.path.join(IMAGE_BASE_PATH, f"{video_id}_*.webp")
            files = glob.glob(pattern)
            if not files:
                return [base_name]

            def frame_number(filepath):
                return int(os.path.splitext(os.path.basename(filepath))[0].rsplit("_", 1)[-1])

            candidates = [(frame_number(filepath), os.path.basename(filepath)) for filepath in files]
        except (IndexError, ValueError):
            return [base_name]

        return select_surrounding_keyframes(candidates, target_frame)
            
    return [base_name]


@router.get("/video_keyframes/{video_id}")
async def get_video_keyframes(video_id: str):
    """Return every extracted keyframe in a video, ordered by frame ID."""
    validate_video_id(video_id)

    frame_names = runtime.video_frame_mapping.get(video_id)
    if frame_names is None:
        raise HTTPException(
            status_code=404,
            detail=f"No keyframe mapping found for video {video_id}",
        )
    return frame_names


SENTENCE_LEVEL_GEMINI_DIR = BASE_DIR.parent / "results" / "asr" / "transcription" / "sentence_level_gemini"
SENTENCE_LEVEL_DIR = BASE_DIR.parent / "results" / "asr" / "transcription" / "sentence_level"


@lru_cache(maxsize=16)
def load_sentence_timeline(video_id: str) -> tuple[float, list[dict]]:
    fps = load_fps_mapping().get(video_id, 25.0)

    # Priority 1: Read from scene_frame_mapping_sentence_level.json
    try:
        intervals_map = load_sentence_asr_intervals()
        intervals = intervals_map.get(video_id)
        if intervals:
            sentences = []
            for idx, (s_start, s_end, text, _frames_inside) in enumerate(intervals):
                sentences.append({
                    "id": f"{video_id}_{idx}",
                    "text": text,
                    "start": round(s_start / fps, 2),
                    "end": round(s_end / fps, 2),
                    "start_frame_id": s_start,
                    "end_frame_id": s_end,
                })
            return fps, sentences
    except Exception as e:
        print(f"[load_sentence_timeline] Error reading scene_frame_mapping_sentence_level: {e}")

    # Priority 2: Fallback to individual raw transcript files
    trans_path = SENTENCE_LEVEL_GEMINI_DIR / f"{video_id}.json"
    if not trans_path.exists():
        trans_path = SENTENCE_LEVEL_DIR / f"{video_id}.json"
    if not trans_path.exists():
        return fps, []

    try:
        with trans_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except Exception:
        return fps, []

    sentences = []
    if isinstance(data, list):
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            try:
                start = float(item.get("start", 0))
                end = float(item.get("end", 0))
            except (ValueError, TypeError):
                continue
            text = str(item.get("text") or item.get("summary") or "").strip()
            if not text:
                continue
            sentences.append({
                "id": f"{video_id}_{idx}",
                "text": text,
                "start": start,
                "end": end,
                "start_frame_id": int(start * fps + 0.5),
                "end_frame_id": int(end * fps + 0.5),
            })
    return fps, sentences


@router.get("/video_timeline/{video_id}")
async def get_video_timeline(video_id: str):
    """Return full-video keyframes, word timestamps, and sentence-level transcriptions mapped to frame IDs."""
    validate_video_id(video_id)
    frame_names = runtime.video_frame_mapping.get(video_id)
    if frame_names is None:
        frame_mapping = await asyncio.to_thread(load_video_frame_mapping)
        frame_names = frame_mapping.get(video_id)
    if frame_names is None:
        raise HTTPException(
            status_code=404,
            detail=f"No keyframe mapping found for video {video_id}",
        )

    try:
        fps, words = await asyncio.to_thread(load_word_timeline, video_id)
    except Exception:
        fps = load_fps_mapping().get(video_id, 25.0)
        words = []

    _, sentences = await asyncio.to_thread(load_sentence_timeline, video_id)

    return {
        "video_id": video_id,
        "fps": fps,
        "frames": frame_names,
        "words": words,
        "sentences": sentences,
    }

@router.post("/upload_image")
async def upload_image(image: UploadFile = File(...)):
    if not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid file type.")
    
    temp_filename = f"{uuid.uuid4()}.jpg"
    temp_filepath = TEMP_UPLOAD_DIR / temp_filename
    
    def write_and_convert_file():
        from PIL import Image
        import io
        img_bytes = image.file.read()
        try:
            with Image.open(io.BytesIO(img_bytes)) as pil_img:
                if pil_img.mode in ("RGBA", "P"):
                    pil_img = pil_img.convert("RGB")
                pil_img.save(temp_filepath, format="JPEG")
        except Exception as e:
            # Fallback to direct write if PIL fails
            with temp_filepath.open("wb") as buffer:
                buffer.write(img_bytes)
            
    try:
        await asyncio.to_thread(write_and_convert_file)
    except Exception as e:
        print(f"File upload disk write failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to write uploaded image: {e}")
        
    return {"temp_image_name": temp_filename}

@router.get("/audio/list")
async def list_audio():
    try:
        files = [f.name for f in AUDIO_DIR.iterdir() if f.is_file() and f.suffix.lower() == ".mp3"]
        return {"tracks": sorted(files)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/audio/upload")
async def upload_audio(files: list[UploadFile] = File(...)):
    uploaded = []
    for f in files:
        if not f.filename.lower().endswith(".mp3"):
            continue
        filepath = AUDIO_DIR / f.filename
        try:
            with filepath.open("wb") as buffer:
                shutil.copyfileobj(f.file, buffer)
            uploaded.append(f.filename)
        except Exception as e:
            print(f"Audio upload failed for {f.filename}: {e}")
    return {"uploaded": uploaded}

@router.get("/audio/file/{filename}")
async def get_audio_file(filename: str):
    filepath = AUDIO_DIR / filename
    if not filepath.exists() or filepath.suffix.lower() != ".mp3":
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(filepath, media_type="audio/mpeg", headers={"Cache-Control": "public, max-age=86400"})

@router.get("/proxy_image")
async def proxy_image(url: str):
    parsed_url = urlparse(url)
    if parsed_url.scheme not in {"http", "https"}:
        raise HTTPException(status_code=400, detail="Invalid URL")
    try:
        def fetch_image():
            # Image-result URLs are commonly hosted by sites that reject the
            # minimal default requests headers.  Use browser-like headers and
            # follow redirects so Google/Tavily result links can be fetched.
            resp = requests.get(
                url,
                stream=True,
                timeout=(10, 30),
                allow_redirects=True,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                    "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
                    "Accept-Language": "en-US,en;q=0.9",
                    "Referer": "https://www.google.com/",
                },
            )
            resp.raise_for_status()
            content_type = resp.headers.get("Content-Type", "").split(";", 1)[0].lower()
            if not content_type.startswith("image/"):
                raise ValueError(f"Remote URL returned {content_type or 'non-image content'}")
            extension = mimetypes.guess_extension(content_type) or ".jpg"
            temp_filename = f"proxy_{uuid.uuid4()}{extension}"
            temp_filepath = TEMP_UPLOAD_DIR / temp_filename
            with temp_filepath.open("wb") as buffer:
                for chunk in resp.iter_content(chunk_size=8192):
                    if chunk:
                        buffer.write(chunk)
            return temp_filepath
            
        temp_filepath = await asyncio.to_thread(fetch_image)
        return FileResponse(temp_filepath, headers={"Cache-Control": "public, max-age=86400"})
    except Exception as e:
        print(f"Proxy image failed for {url}: {e}")
        raise HTTPException(status_code=502, detail=f"Unable to fetch remote image: {e}")


FRAMEIC_MAPPING_PATHS = [
    BASE_DIR / "storage" / "frameic_ocr_asr_mapping.json",
]
SENTENCE_MAPPING_PATHS = [
    BASE_DIR / "storage" / "scene_frame_mapping_sentence_level.json",
]
OCR_RESULTS_DIR = BASE_DIR.parent / "results" / "ocr_vlm"


@lru_cache(maxsize=1)
def load_frameic_mapping() -> dict[str, dict]:
    for path in FRAMEIC_MAPPING_PATHS:
        if path.is_file():
            try:
                with path.open("r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"[load_frameic_mapping] Error loading {path}: {e}")
    return {}


@lru_cache(maxsize=1)
def load_sentence_asr_intervals() -> dict[str, list[tuple[int, int, str, set[str]]]]:
    for path in SENTENCE_MAPPING_PATHS:
        if path.is_file():
            try:
                with path.open("r", encoding="utf-8") as file:
                    data = json.load(file)
                video_intervals: dict[str, list[tuple[int, int, str, set[str]]]] = {}
                for item in data.values():
                    if not isinstance(item, dict):
                        continue
                    vid = item.get("video_id")
                    start_id = item.get("start_id")
                    end_id = item.get("end_id")
                    text = str(item.get("summary") or "").strip()
                    frames_inside = set(os.path.splitext(os.path.basename(f))[0] for f in item.get("frame_inside", []))
                    if vid and text:
                        if vid not in video_intervals:
                            video_intervals[vid] = []
                        s_id = int(start_id) if start_id is not None else 0
                        e_id = int(end_id) if end_id is not None else s_id
                        video_intervals[vid].append((s_id, e_id, text, frames_inside))
                for vid in video_intervals:
                    video_intervals[vid].sort(key=lambda x: x[0])
                return video_intervals
            except Exception as e:
                print(f"[load_sentence_asr_intervals] Error loading {path}: {e}")
    return {}


def lookup_sentence_asr(video_id: str, frame_id: int, stem: str, tolerance_frames: int = 15) -> str:
    intervals_map = load_sentence_asr_intervals()
    intervals = intervals_map.get(video_id)
    if not intervals:
        return ""

    # 1. First priority: Check exact frame_inside inclusion
    for s_start, s_end, text, frames_inside in intervals:
        if stem in frames_inside:
            return text

    # 2. Second priority: Check frame_id range with tolerance
    matched = []
    for s_start, s_end, text, _ in intervals:
        if (s_start - tolerance_frames) <= frame_id <= (s_end + tolerance_frames):
            matched.append(text)
    if matched:
        seen = set()
        unique = []
        for t in matched:
            if t not in seen:
                seen.add(t)
                unique.append(t)
        return " ".join(unique)
    return ""


@router.get("/media/frame_info")
@router.get("/frame_info")
async def get_frame_info(frame_name: str):
    """Retrieve metadata (OCR text, sentence-level ASR text, shot_id, video_id) for a keyframe."""
    if not frame_name:
        raise HTTPException(status_code=400, detail="frame_name is required")
    stem = os.path.splitext(os.path.basename(frame_name))[0]

    parts = stem.split("_")
    video_id = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else ""
    shot_id = parts[2] if len(parts) >= 3 else ""
    try:
        frame_id = int(parts[3]) if len(parts) >= 4 else 0
    except ValueError:
        frame_id = 0

    ocr_text = ""
    asr_text = ""

    # 1. Look up document in Meilisearch index
    if runtime.meili_client:
        try:
            index = runtime.meili_client.index(OCR_ASR_INDEX_NAME)
            doc = None
            try:
                doc = index.get_document(stem)
            except Exception:
                doc = None

            if doc:
                data = doc if isinstance(doc, dict) else getattr(doc, "__dict__", {})
                if not data and hasattr(doc, "get"):
                    data = doc
                if not ocr_text:
                    ocr_text = data.get("ocr_text", "") or ""
                if not asr_text:
                    asr_text = data.get("asr_text", "") or ""
                if not video_id and data.get("video_id"):
                    video_id = data.get("video_id")
                if not shot_id and data.get("shot_id"):
                    shot_id = str(data.get("shot_id"))
                if frame_id == 0 and data.get("frame_id"):
                    frame_id = data.get("frame_id")
        except Exception:
            pass

    # 2. Check frameic_ocr_asr_mapping if present
    if not ocr_text or not asr_text:
        frameic_map = load_frameic_mapping()
        if frameic_map and stem in frameic_map:
            f_item = frameic_map[stem]
            if not ocr_text:
                ocr_text = f_item.get("ocr_text", "")
            if not asr_text:
                asr_text = f_item.get("asr_text", "")
            if not video_id:
                video_id = f_item.get("video_id", video_id)
            if not shot_id:
                shot_id = str(f_item.get("shot_id", shot_id))
            if frame_id == 0:
                frame_id = f_item.get("frame_id", frame_id)

    # 3. Direct disk fallback for OCR text
    if not ocr_text:
        ocr_file = OCR_RESULTS_DIR / f"{stem}.txt"
        if ocr_file.is_file():
            try:
                with ocr_file.open("r", encoding="utf-8", errors="ignore") as f:
                    ocr_text = f.read().strip()
            except Exception:
                pass

    # 3. Direct mapping fallback for sentence-level ASR text
    if not asr_text and video_id:
        try:
            asr_text = lookup_sentence_asr(video_id, frame_id, stem)
        except Exception:
            pass

    return {
        "frame_name": stem,
        "video_id": video_id,
        "shot_id": str(shot_id),
        "frame_id": frame_id,
        "ocr_text": ocr_text,
        "asr_text": asr_text,
    }
