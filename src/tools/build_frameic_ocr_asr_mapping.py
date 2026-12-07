#!/usr/bin/env python3
"""
Tool: build_frameic_ocr_asr_mapping.py
Chức năng:
1. Đọc danh sách tất cả keyframes từ storage/video_frame_mapping.json.
2. Đọc OCR text từ results/ocr_vlm/{stem}.txt bằng đa luồng (ThreadPoolExecutor).
3. Khớp ASR sentence-level text từ storage/scene_frame_mapping_sentence_level.json (ưu tiên frame_inside, sau đó theo frame_id interval).
4. Xuất ra file storage/frameic_ocr_asr_mapping.json dạng:
   {
       "stem": {
           "id": stem,
           "video_id": video_id,
           "shot_id": shot_id,
           "frame_id": frame_id,
           "file_path": f"/keyframes/{stem}.webp",
           "ocr_text": ocr_content,
           "asr_text": asr_content
       }
   }
"""

import argparse
import bisect
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parents[2]
STORAGE_DIR = BASE_DIR / "storage"
DEFAULT_VIDEO_MAPPING = STORAGE_DIR / "video_frame_mapping.json"
DEFAULT_SENTENCE_MAPPING = STORAGE_DIR / "scene_frame_mapping_sentence_level.json"
DEFAULT_OCR_DIR = BASE_DIR.parent / "results" / "ocr_vlm"
DEFAULT_OUTPUT_PATH = STORAGE_DIR / "frameic_ocr_asr_mapping.json"


def parse_frame_info(frame_name: str) -> Optional[Tuple[str, str, str, int]]:
    """Phân tích tên file frame: L30_V040_0016_000863.webp -> (stem, video_id, shot_id, frame_id)."""
    stem = os.path.splitext(frame_name)[0]
    parts = stem.split("_")
    if len(parts) >= 4:
        video_id = f"{parts[0]}_{parts[1]}"
        shot_id = parts[2]
        try:
            frame_id = int(parts[3])
            return stem, video_id, shot_id, frame_id
        except ValueError:
            pass
    return None


def load_asr_intervals(sentence_mapping_path: Path) -> Tuple[Dict[str, List[Tuple[int, int, str, set]]], Dict[str, str]]:
    """
    Đọc mapping ASR sentence level.
    Trả về:
    - video_intervals: { video_id: [(start_id, end_id, text, frames_inside_stems)] }
    - exact_frame_to_text: { stem: text } (cho các frame nằm trực tiếp trong frame_inside)
    """
    if not sentence_mapping_path.exists():
        print(f"[WARNING] Không tìm thấy {sentence_mapping_path}, ASR text sẽ để trống.")
        return {}, {}

    print(f"[*] Đang đọc ASR sentence mapping từ: {sentence_mapping_path}...")
    with open(sentence_mapping_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    video_intervals: Dict[str, List[Tuple[int, int, str, set]]] = {}
    exact_frame_to_text: Dict[str, str] = {}

    for scene_id, item in data.items():
        if not isinstance(item, dict):
            continue
        vid = item.get("video_id")
        start_id = item.get("start_id")
        end_id = item.get("end_id")
        text = str(item.get("summary") or "").strip()
        raw_frames = item.get("frame_inside", [])
        frame_stems = set(os.path.splitext(os.path.basename(f))[0] for f in raw_frames)

        if text:
            for f_stem in frame_stems:
                exact_frame_to_text[f_stem] = text

        if vid and text and start_id is not None and end_id is not None:
            if vid not in video_intervals:
                video_intervals[vid] = []
            video_intervals[vid].append((int(start_id), int(end_id), text, frame_stems))

    for vid in video_intervals:
        video_intervals[vid].sort(key=lambda x: x[0])

    print(f"[+] Đã tải ASR mapping: {len(exact_frame_to_text)} exact frames, {len(video_intervals)} videos có intervals.")
    return video_intervals, exact_frame_to_text


def find_asr_text(
    video_intervals: Dict[str, List[Tuple[int, int, str, set]]],
    exact_frame_to_text: Dict[str, str],
    video_id: str,
    frame_id: int,
    stem: str,
    tolerance_frames: int = 15,
) -> str:
    """Tìm ASR text cho frame: Ưu tiên exact match từ frame_inside, sau đó tìm theo interval frame_id."""
    if stem in exact_frame_to_text:
        return exact_frame_to_text[stem]

    intervals = video_intervals.get(video_id)
    if not intervals:
        return ""

    matched_texts = []
    starts = [iv[0] for iv in intervals]
    idx = bisect.bisect_right(starts, frame_id + tolerance_frames)

    for i in range(max(0, idx - 5), min(len(intervals), idx + 2)):
        s_start, s_end, s_text, _ = intervals[i]
        if (s_start - tolerance_frames) <= frame_id <= (s_end + tolerance_frames):
            matched_texts.append(s_text)

    if matched_texts:
        seen = set()
        unique = []
        for t in matched_texts:
            if t not in seen:
                seen.add(t)
                unique.append(t)
        return " ".join(unique)
    return ""


def read_ocr_file(ocr_path: Path) -> str:
    try:
        if ocr_path.exists():
            with open(ocr_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read().strip()
    except Exception:
        pass
    return ""


def main():
    parser = argparse.ArgumentParser(description="Build consolidated frameic_ocr_asr_mapping.json")
    parser.add_argument("--video-mapping", type=Path, default=DEFAULT_VIDEO_MAPPING, help="Path to video_frame_mapping.json")
    parser.add_argument("--sentence-mapping", type=Path, default=DEFAULT_SENTENCE_MAPPING, help="Path to scene_frame_mapping_sentence_level.json")
    parser.add_argument("--ocr-dir", type=Path, default=DEFAULT_OCR_DIR, help="Path to OCR text files")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output path for frameic_ocr_asr_mapping.json")
    parser.add_argument("--workers", type=int, default=32, help="Number of worker threads for reading OCR files")
    parser.add_argument("--batch-size", type=int, default=20000, help="Batch size for parallel processing")
    args = parser.parse_args()

    sys.stdout.reconfigure(line_buffering=True)

    if not args.video_mapping.exists():
        print(f"[ERROR] Không tìm thấy file {args.video_mapping}")
        sys.exit(1)

    print(f"[*] Đang đọc danh sách keyframes từ: {args.video_mapping}...")
    with open(args.video_mapping, "r", encoding="utf-8") as f:
        video_mapping = json.load(f)

    all_frames = []
    for vid, frames in video_mapping.items():
        all_frames.extend(frames)
    total_frames = len(all_frames)
    print(f"[+] Tổng số keyframes: {total_frames} (từ {len(video_mapping)} videos)")

    video_intervals, exact_frame_to_text = load_asr_intervals(args.sentence_mapping)

    print(f"\n==================================================")
    print(f"Bắt đầu xây dựng mapping: {args.output}")
    print(f"==================================================")

    result_mapping: Dict[str, Dict[str, Any]] = {}
    overall_start = time.time()
    num_batches = (total_frames + args.batch_size - 1) // args.batch_size
    ocr_count = 0
    asr_count = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for batch_idx in range(num_batches):
            b_start = batch_idx * args.batch_size
            b_end = min(b_start + args.batch_size, total_frames)
            batch_frames = all_frames[b_start:b_end]

            ocr_paths = []
            parsed_metadata = []
            for fname in batch_frames:
                info = parse_frame_info(fname)
                if info:
                    stem, vid, shot_id, frame_id = info
                    parsed_metadata.append(info)
                    ocr_paths.append(args.ocr_dir / f"{stem}.txt")
                else:
                    parsed_metadata.append(None)
                    ocr_paths.append(None)

            ocr_texts = list(executor.map(read_ocr_file, ocr_paths))

            for (info, ocr_text) in zip(parsed_metadata, ocr_texts):
                if not info:
                    continue
                stem, vid, shot_id, frame_id = info
                asr_text = find_asr_text(video_intervals, exact_frame_to_text, vid, frame_id, stem)

                if ocr_text:
                    ocr_count += 1
                if asr_text:
                    asr_count += 1

                result_mapping[stem] = {
                    "id": stem,
                    "video_id": vid,
                    "shot_id": str(shot_id),
                    "frame_id": frame_id,
                    "file_path": f"/keyframes/{stem}.webp",
                    "ocr_text": ocr_text,
                    "asr_text": asr_text,
                }

            processed = len(result_mapping)
            elapsed = time.time() - overall_start
            rate = processed / elapsed if elapsed > 0 else 0
            print(
                f"  -> Batch {batch_idx + 1}/{num_batches} | "
                f"Đã xử lý: {processed}/{total_frames} ({processed/total_frames*100:.1f}%) | "
                f"Tốc độ: {rate:.1f} frames/s"
            )

    print(f"\n[*] Đang ghi mapping vào file {args.output}...")
    t_write = time.time()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result_mapping, f, ensure_ascii=False)
    write_time = time.time() - t_write

    total_time = time.time() - overall_start
    file_size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"\n[THÀNH CÔNG] Đã tạo xong '{args.output}'!")
    print(f"- Tổng số frames: {len(result_mapping)}")
    print(f"- Frames có OCR text: {ocr_count} ({ocr_count/len(result_mapping)*100:.1f}%)")
    print(f"- Frames có ASR text: {asr_count} ({asr_count/len(result_mapping)*100:.1f}%)")
    print(f"- Dung lượng file: {file_size_mb:.2f} MB")
    print(f"- Ghi đĩa: {write_time:.2f}s | Tổng thời gian: {total_time:.2f}s")


if __name__ == "__main__":
    main()

