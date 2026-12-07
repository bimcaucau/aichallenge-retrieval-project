#!/usr/bin/env python3
"""
Tool: push_ocr_asr_meilisearch.py
Chức năng:
1. Đọc danh sách keyframes từ storage/video_frame_mapping.json (~398,962 frames).
2. Đọc OCR text tương ứng từ results/ocr_vlm/{stem}.txt bằng đa luồng (ThreadPoolExecutor).
3. Khớp ASR sentence-level text tương ứng từ storage/scene_frame_mapping_sentence_level.json theo frame_id.
4. Tạo và đẩy documents vào Meilisearch index bằng cơ chế streaming batch, giải phóng RAM liên tục & hiển thị bằng tqdm.

Cấu hình index:
- Primary key: "id" (stem của keyframe, vd: L21_V001_0001_000000)
- Searchable attributes: ["ocr_text", "asr_text"]
- Filterable attributes: ["video_id"]
"""

import argparse
import bisect
import gc
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import meilisearch
from dotenv import load_dotenv
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

DEFAULT_MEILISEARCH_HOST = os.getenv("MEILISEARCH_HOST", "http://127.0.0.1:7700")
DEFAULT_OCR_ASR_INDEX = os.getenv("OCR_ASR_INDEX_NAME", "ocr_asr")

DEFAULT_OCR_DIR = BASE_DIR.parent / "results" / "ocr_vlm"
STORAGE_DIR = BASE_DIR / "storage"
DEFAULT_VIDEO_MAPPING_FILE = STORAGE_DIR / "video_frame_mapping.json"
DEFAULT_SENTENCE_MAPPING_FILE = STORAGE_DIR / "scene_frame_mapping_sentence_level.json"


def parse_frame_info(frame_name: str) -> Optional[Tuple[str, str, str, int]]:
    """Phân tích tên file frame: L21_V001_0001_000000.webp -> (stem, video_id, shot_id, frame_id)."""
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


def load_asr_intervals(sentence_mapping_path: Path) -> Dict[str, List[Tuple[int, int, str]]]:
    """Đọc scene_frame_mapping_sentence_level.json và gom nhóm intervals theo video_id."""
    if not sentence_mapping_path.exists():
        print(f"[WARNING] Không tìm thấy {sentence_mapping_path}, ASR text sẽ để trống.")
        return {}

    print(f"[*] Đang đọc ASR sentence mapping từ: {sentence_mapping_path}...")
    with open(sentence_mapping_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    video_intervals: Dict[str, List[Tuple[int, int, str]]] = {}
    for scene_id, item in data.items():
        if not isinstance(item, dict):
            continue
        vid = item.get("video_id")
        start_id = item.get("start_id")
        end_id = item.get("end_id")
        text = str(item.get("summary") or "").strip()
        if vid and start_id is not None and end_id is not None and text:
            if vid not in video_intervals:
                video_intervals[vid] = []
            video_intervals[vid].append((int(start_id), int(end_id), text))

    for vid in video_intervals:
        video_intervals[vid].sort(key=lambda x: x[0])

    print(f"[+] Đã tải ASR intervals cho {len(video_intervals)} video.")
    return video_intervals


def find_asr_text(video_intervals: Dict[str, List[Tuple[int, int, str]]], video_id: str, frame_id: int, tolerance_frames: int = 12) -> str:
    """Tìm lời thoại ASR khớp với frame_id của video."""
    intervals = video_intervals.get(video_id)
    if not intervals:
        return ""

    matched_texts = []
    starts = [iv[0] for iv in intervals]
    idx = bisect.bisect_right(starts, frame_id + tolerance_frames)

    for i in range(max(0, idx - 5), min(len(intervals), idx + 2)):
        s_start, s_end, s_text = intervals[i]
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
    """Đọc nội dung file OCR text."""
    try:
        if ocr_path.exists():
            with open(ocr_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read().strip()
    except Exception:
        pass
    return ""


def configure_meilisearch_index(client: meilisearch.Client, index_name: str, recreate: bool = False) -> meilisearch.index.Index:
    """Tạo hoặc cấu hình index Meilisearch."""
    existing_indexes = [idx.uid for idx in client.get_indexes().get("results", [])]
    if index_name in existing_indexes:
        if recreate:
            print(f"[-] Xóa index cũ '{index_name}' để tạo mới...")
            task = client.delete_index(index_name)
            client.wait_for_task(task.task_uid, timeout_in_ms=600000)
            print(f"[+] Đã xóa index cũ.")
            task = client.create_index(index_name, {"primaryKey": "id"})
            client.wait_for_task(task.task_uid, timeout_in_ms=600000)
            index = client.index(index_name)
        else:
            print(f"[*] Index '{index_name}' đã tồn tại, tiếp tục cập nhật.")
            index = client.index(index_name)
    else:
        print(f"[+] Tạo mới index '{index_name}' với primaryKey='id'...")
        task = client.create_index(index_name, {"primaryKey": "id"})
        client.wait_for_task(task.task_uid, timeout_in_ms=600000)
        index = client.index(index_name)

    print(f"[*] Cấu hình Settings cho index '{index_name}'...")
    settings = {
        "searchableAttributes": ["ocr_text", "asr_text"],
        # ``id`` is required for the runtime blacklist predicate:
        # id NOT IN [dropped frame stems].
        "filterableAttributes": ["id", "video_id"],
        "proximityPrecision": "byAttribute",
        "rankingRules": [
            "words",
            "exactness",
            "attribute",
            "sort",
        ],
        "typoTolerance": {
            "enabled": False,
        },
        "searchCutoffMs": 300,
        "pagination": {
            "maxTotalHits": 50000,
        },
    }
    task = index.update_settings(settings)
    client.wait_for_task(task.task_uid, timeout_in_ms=600000)
    print(f"[+] Cập nhật settings thành công (searchable: ocr_text, asr_text; filterable: id, video_id; proximityPrecision: byAttribute).")
    return index


def main():
    parser = argparse.ArgumentParser(description="Push OCR and ASR annotations per keyframe to Meilisearch with high performance streaming")
    parser.add_argument("--host", default=DEFAULT_MEILISEARCH_HOST, help="Meilisearch host URL")
    parser.add_argument("--index-name", default=DEFAULT_OCR_ASR_INDEX, help="Target index name")
    parser.add_argument("--batch-size", type=int, default=10000, help="Document batch size for ingestion")
    parser.add_argument("--workers", type=int, default=32, help="Number of worker threads for reading OCR files")
    parser.add_argument("--video-mapping", type=Path, default=DEFAULT_VIDEO_MAPPING_FILE, help="Path to video_frame_mapping.json")
    parser.add_argument("--sentence-mapping", type=Path, default=DEFAULT_SENTENCE_MAPPING_FILE, help="Path to scene_frame_mapping_sentence_level.json")
    parser.add_argument("--ocr-dir", type=Path, default=DEFAULT_OCR_DIR, help="Path to OCR text files directory")
    parser.add_argument("--frameic-mapping", type=Path, default=STORAGE_DIR / "frameic_ocr_asr_mapping.json", help="Path to prebuilt frameic_ocr_asr_mapping.json")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of keyframes to index (0 for all)")
    parser.add_argument("--recreate", action="store_true", help="Recreate index if already exists")
    parser.add_argument("--configure-only", action="store_true", help="Only apply index settings (including blacklist filtering); do not re-index documents")
    parser.add_argument("--wait", action="store_true", help="Wait for each batch task to finish before next batch")
    args = parser.parse_args()

    sys.stdout.reconfigure(line_buffering=True)

    host_url = args.host
    if not host_url.startswith("http://") and not host_url.startswith("https://"):
        host_url = f"http://{host_url}"

    print(f"Kết nối tới Meilisearch tại: {host_url}")
    client = meilisearch.Client(host_url)
    healthy = False
    try:
        healthy = client.is_healthy()
    except Exception:
        healthy = False

    if not healthy:
        for fallback in ["http://127.0.0.1:7700", "http://localhost:7700", "http://opencubee2_meilisearch:7700"]:
            if fallback == host_url:
                continue
            try:
                test_client = meilisearch.Client(fallback)
                if test_client.is_healthy():
                    print(f"[+] Fallback kết nối Meilisearch thành công tại: {fallback}")
                    client = test_client
                    healthy = True
                    break
            except Exception:
                continue

    if not healthy:
        print(f"[ERROR] Không thể kết nối tới Meilisearch tại {host_url}")
        sys.exit(1)
    print(f"[+] Kết nối Meilisearch thành công.")

    # Chuẩn bị index
    index = configure_meilisearch_index(client, args.index_name, recreate=args.recreate)
    if args.configure_only:
        print("[+] Index settings applied; no documents were re-indexed.")
        return

    # A rebuild must not bring permanently dropped frames back into OCR search.
    dropped_path = Path(os.getenv("DROPPED_FRAMES_PATH", STORAGE_DIR / "dropped_frames.json"))
    dropped_ids = set()
    if dropped_path.exists():
        with dropped_path.open("r", encoding="utf-8") as registry_file:
            dropped_payload = json.load(registry_file)
        dropped_ids = {Path(name).stem for name in dropped_payload.get("frames", {})}
        print(f"[*] Skipping {len(dropped_ids)} dropped frames from {dropped_path}.")

    # Nạp từ file mapping prebuilt nếu có
    if args.frameic_mapping and args.frameic_mapping.exists():
        print(f"[*] Tìm thấy mapping prebuilt: {args.frameic_mapping}. Đang nạp...")
        with open(args.frameic_mapping, "r", encoding="utf-8") as f:
            mapping_data = json.load(f)

        all_docs = list(mapping_data.values()) if isinstance(mapping_data, dict) else mapping_data
        all_docs = [doc for doc in all_docs if str(doc.get("id", "")) not in dropped_ids]
        del mapping_data
        gc.collect()

        if args.limit > 0:
            all_docs = all_docs[:args.limit]

        total_frames = len(all_docs)
        print(f"[+] Đang đẩy {total_frames} documents lên Meilisearch...")

        start_time = time.time()
        last_task = None
        
        with tqdm(total=total_frames, desc="Indexing Prebuilt Mapping", unit="doc") as pbar:
            num_batches = (total_frames + args.batch_size - 1) // args.batch_size
            for b_idx in range(num_batches):
                b_start = b_idx * args.batch_size
                b_end = min(b_start + args.batch_size, total_frames)
                batch_docs = all_docs[b_start:b_end]

                last_task = index.add_documents(batch_docs, primary_key="id")
                if args.wait:
                    client.wait_for_task(last_task.task_uid, timeout_in_ms=600000)
                
                pbar.update(len(batch_docs))
                del batch_docs
                gc.collect()

        if last_task and not args.wait:
            print("[*] Đang chờ Meilisearch hoàn tất các tác vụ hàng đợi...")
            client.wait_for_task(last_task.task_uid, timeout_in_ms=600000)

        stats = index.get_stats()
        print(f"\n[THÀNH CÔNG] Đã lập chỉ mục xong cho '{args.index_name}'!")
        print(f"Tổng số tài liệu: {stats.number_of_documents}")
        print(f"Tổng thời gian: {time.time() - start_time:.2f}s")
        return

    # 1. Đọc video_frame_mapping.json
    if not args.video_mapping.exists():
        print(f"[ERROR] Không tìm thấy file {args.video_mapping}")
        sys.exit(1)

    print(f"[*] Đang đọc danh sách keyframe từ: {args.video_mapping}...")
    with open(args.video_mapping, "r", encoding="utf-8") as f:
        video_mapping = json.load(f)

    all_frames = []
    for vid, frames in video_mapping.items():
        all_frames.extend(frames)

    del video_mapping
    gc.collect()

    if args.limit > 0:
        all_frames = all_frames[:args.limit]

    total_frames = len(all_frames)
    print(f"[+] Tổng số keyframes cần xử lý: {total_frames}")

    # 2. Đọc ASR sentence mapping
    asr_intervals = load_asr_intervals(args.sentence_mapping)

    # 3. Đọc OCR đa luồng & đẩy streaming theo batch
    print(f"\n==================================================")
    print(f"Bắt đầu đẩy streaming dữ liệu lên '{args.index_name}'")
    print(f"==================================================")

    num_batches = (total_frames + args.batch_size - 1) // args.batch_size
    overall_start_time = time.time()
    last_task = None

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        with tqdm(total=total_frames, desc="Processing & Indexing", unit="frame") as pbar:
            for batch_idx in range(num_batches):
                batch_start = batch_idx * args.batch_size
                batch_end = min(batch_start + args.batch_size, total_frames)
                batch_frame_names = all_frames[batch_start:batch_end]

                # Parse metadata & chuẩn bị ocr paths
                ocr_paths = []
                parsed_metadata = []
                for fname in batch_frame_names:
                    if Path(fname).stem in dropped_ids:
                        parsed_metadata.append(None)
                        ocr_paths.append(None)
                        continue
                    info = parse_frame_info(fname)
                    if info:
                        stem, vid, shot_id, frame_id = info
                        parsed_metadata.append(info)
                        ocr_paths.append(args.ocr_dir / f"{stem}.txt")
                    else:
                        parsed_metadata.append(None)
                        ocr_paths.append(None)

                # Đọc OCR song song bằng ThreadPoolExecutor
                def safe_read(p):
                    return read_ocr_file(p) if p else ""

                ocr_texts = list(executor.map(safe_read, ocr_paths))

                # Ghép document batch
                batch_docs = []
                for (info, ocr_text) in zip(parsed_metadata, ocr_texts):
                    if not info:
                        continue
                    stem, vid, shot_id, frame_id = info
                    asr_text = find_asr_text(asr_intervals, vid, frame_id)

                    batch_docs.append({
                        "id": stem,
                        "video_id": vid,
                        "shot_id": str(shot_id),
                        "frame_id": frame_id,
                        "file_path": f"/keyframes/{stem}.webp",
                        "ocr_text": ocr_text,
                        "asr_text": asr_text,
                    })

                # Đẩy batch sang Meilisearch
                if batch_docs:
                    last_task = index.add_documents(batch_docs, primary_key="id")
                    if args.wait:
                        client.wait_for_task(last_task.task_uid, timeout_in_ms=600000)

                pbar.update(len(batch_frame_names))

                # Giải phóng RAM ngay lập tức sau mỗi batch
                del ocr_paths, parsed_metadata, ocr_texts, batch_docs
                gc.collect()

    if last_task and not args.wait:
        print("[*] Đang chờ Meilisearch hoàn tất các tác vụ hàng đợi...")
        client.wait_for_task(last_task.task_uid, timeout_in_ms=600000)

    stats = index.get_stats()
    print(f"\n[THÀNH CÔNG] Đã lập chỉ mục xong cho '{args.index_name}'!")
    print(f"Tổng số tài liệu: {stats.number_of_documents}")
    print(f"Tổng thời gian: {time.time() - overall_start_time:.2f} giây.")


if __name__ == "__main__":
    main()
