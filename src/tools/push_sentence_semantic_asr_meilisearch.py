#!/usr/bin/env python3
"""
Tool: push_sentence_semantic_asr_meilisearch.py
Chức năng:
1. Đọc storage/scene_frame_mapping.json -> Đẩy vào Meilisearch index `semantic_asr`
2. Đọc storage/scene_frame_mapping_sentence_level.json -> Đẩy vào Meilisearch index `semantic_asr_sentence_level`

Cấu hình index:
- Primary key: "id"
- Searchable attributes: ["summary"]
- Filterable attributes: ["video_id", "frame_inside"]
- Đẩy streaming theo batch, giải phóng RAM liên tục & hiển thị bằng tqdm.
"""

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import meilisearch
from dotenv import load_dotenv
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

DEFAULT_MEILISEARCH_HOST = os.getenv("MEILISEARCH_HOST", "http://127.0.0.1:7700")
DEFAULT_SEMANTIC_INDEX = os.getenv("SEMANTIC_ASR_INDEX_NAME", "semantic_asr")
DEFAULT_SENTENCE_INDEX = os.getenv("SEMANTIC_ASR_SENTENCE_LEVEL_INDEX_NAME", "semantic_asr_sentence_level")

STORAGE_DIR = BASE_DIR / "storage"
DEFAULT_SEMANTIC_MAPPING_FILE = STORAGE_DIR / "scene_frame_mapping.json"
DEFAULT_SENTENCE_MAPPING_FILE = STORAGE_DIR / "scene_frame_mapping_sentence_level.json"


def prepare_documents(mapping_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Chuyển đổi dictionary scene mapping sang danh sách Meilisearch documents."""
    docs = []
    for scene_id, item in mapping_dict.items():
        if not isinstance(item, dict):
            continue
        
        doc_id = str(scene_id).strip()
        video_id = str(item.get("video_id", ""))
        start_id = int(item.get("start_id", 0))
        end_id = int(item.get("end_id", 0))
        summary = str(item.get("summary", "")).strip()
        frame_inside = item.get("frame_inside", [])
        if not isinstance(frame_inside, list):
            frame_inside = []

        docs.append({
            "id": doc_id,
            "scene_id": doc_id,
            "video_id": video_id,
            "start_id": start_id,
            "end_id": end_id,
            "summary": summary,
            "frame_inside": frame_inside,
        })
    return docs


def configure_and_push_index(
    client: meilisearch.Client,
    index_name: str,
    documents: List[Dict[str, Any]],
    batch_size: int = 5000,
    recreate: bool = False,
    wait: bool = False,
):
    print(f"\n==================================================")
    print(f"Bắt đầu đẩy index: '{index_name}' ({len(documents)} documents)")
    print(f"==================================================")

    # Kiểm tra xem index đã tồn tại chưa
    existing_indexes = [idx.uid for idx in client.get_indexes().get("results", [])]
    if index_name in existing_indexes:
        if recreate:
            print(f"[-] Xóa index cũ '{index_name}' để tạo mới...")
            task = client.delete_index(index_name)
            client.wait_for_task(task.task_uid, timeout_in_ms=600000)
            print(f"[+] Đã xóa index cũ.")
            index = client.create_index(index_name, {"primaryKey": "id"})
            client.wait_for_task(index.task_uid, timeout_in_ms=600000)
        else:
            print(f"[*] Index '{index_name}' đã tồn tại, tiếp tục cập nhật.")
            index = client.index(index_name)
    else:
        print(f"[+] Tạo mới index '{index_name}' với primaryKey='id'...")
        task = client.create_index(index_name, {"primaryKey": "id"})
        client.wait_for_task(task.task_uid, timeout_in_ms=600000)
        index = client.index(index_name)

    # Cập nhật settings
    print(f"[*] Cấu hình Settings cho index '{index_name}'...")
    settings = {
        "searchableAttributes": ["summary"],
        "filterableAttributes": ["video_id", "frame_inside"],
        "pagination": {
            "maxTotalHits": 50000
        }
    }
    task_settings = index.update_settings(settings)
    client.wait_for_task(task_settings.task_uid, timeout_in_ms=600000)
    print(f"[+] Cập nhật settings thành công (searchable: summary, filterable: video_id, frame_inside).")

    # Đẩy dữ liệu theo streaming batch với tqdm & giải phóng RAM
    total_docs = len(documents)
    num_batches = (total_docs + batch_size - 1) // batch_size
    start_time = time.time()
    last_task = None

    with tqdm(total=total_docs, desc=f"Indexing '{index_name}'", unit="doc") as pbar:
        for batch_idx in range(num_batches):
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, total_docs)
            batch_docs = documents[batch_start:batch_end]

            last_task = index.add_documents(batch_docs, primary_key="id")
            if wait:
                client.wait_for_task(last_task.task_uid, timeout_in_ms=600000)

            pbar.update(len(batch_docs))
            del batch_docs
            gc.collect()

    if last_task and not wait:
        print("[*] Đang chờ Meilisearch hoàn tất các tác vụ hàng đợi...")
        client.wait_for_task(last_task.task_uid, timeout_in_ms=600000)

    stats = index.get_stats()
    print(f"[THÀNH CÔNG] Index '{index_name}' hoàn tất! Tong tg: {time.time() - start_time:.2f}s | Tổng số docs: {stats.number_of_documents}")


def main():
    parser = argparse.ArgumentParser(description="Push Scene & Sentence level ASR mapping to Meilisearch with high performance streaming")
    parser.add_argument("--host", default=DEFAULT_MEILISEARCH_HOST, help="Meilisearch host URL")
    parser.add_argument("--batch-size", type=int, default=5000, help="Batch size for adding documents")
    parser.add_argument("--semantic-mapping", type=Path, default=DEFAULT_SEMANTIC_MAPPING_FILE, help="Path to scene_frame_mapping.json")
    parser.add_argument("--sentence-mapping", type=Path, default=DEFAULT_SENTENCE_MAPPING_FILE, help="Path to scene_frame_mapping_sentence_level.json")
    parser.add_argument("--semantic-index", default=DEFAULT_SEMANTIC_INDEX, help="Index name for semantic ASR")
    parser.add_argument("--sentence-index", default=DEFAULT_SENTENCE_INDEX, help="Index name for sentence-level ASR")
    parser.add_argument("--recreate", action="store_true", help="Recreate index if already exists")
    parser.add_argument("--wait", action="store_true", help="Wait for each batch task before next")
    parser.add_argument("--skip-semantic", action="store_true", help="Skip pushing semantic index")
    parser.add_argument("--skip-sentence", action="store_true", help="Skip pushing sentence-level index")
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

    # 1. Semantic Level (scene_frame_mapping.json)
    if not args.skip_semantic:
        if args.semantic_mapping.exists():
            print(f"\n[*] Đang đọc {args.semantic_mapping}...")
            with open(args.semantic_mapping, "r", encoding="utf-8") as f:
                semantic_data = json.load(f)
            semantic_docs = prepare_documents(semantic_data)
            del semantic_data
            gc.collect()

            configure_and_push_index(
                client=client,
                index_name=args.semantic_index,
                documents=semantic_docs,
                batch_size=args.batch_size,
                recreate=args.recreate,
                wait=args.wait,
            )
            del semantic_docs
            gc.collect()
        else:
            print(f"[WARNING] Không tìm thấy file {args.semantic_mapping}, bỏ qua.")
    else:
        print("[*] Đã bỏ qua Semantic Level (--skip-semantic).")

    # 2. Sentence Level (scene_frame_mapping_sentence_level.json)
    if not args.skip_sentence:
        if args.sentence_mapping.exists():
            print(f"\n[*] Đang đọc {args.sentence_mapping}...")
            with open(args.sentence_mapping, "r", encoding="utf-8") as f:
                sentence_data = json.load(f)
            sentence_docs = prepare_documents(sentence_data)
            del sentence_data
            gc.collect()

            configure_and_push_index(
                client=client,
                index_name=args.sentence_index,
                documents=sentence_docs,
                batch_size=args.batch_size,
                recreate=args.recreate,
                wait=args.wait,
            )
            del sentence_docs
            gc.collect()
        else:
            print(f"[WARNING] Không tìm thấy file {args.sentence_mapping}, bỏ qua.")
    else:
        print("[*] Đã bỏ qua Sentence Level (--skip-sentence).")

    print("\n[HOÀN TẤT] Quá trình đồng bộ ASR semantic & sentence-level lên Meilisearch kết thúc thành công!")


if __name__ == "__main__":
    main()
