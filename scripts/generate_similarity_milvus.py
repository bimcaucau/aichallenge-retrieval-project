import json
import os
from pathlib import Path
import numpy as np

# Thư mục lưu trữ: storage/ của project
# Cho phép override qua biến môi trường hoặc path cứng
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
STORAGE_DIR = PROJECT_ROOT / "storage"

SIMILARITY_THRESHOLD = 0.985
MILVUS_HOST = os.getenv("MILVUS_HOST", "opencubee_milvus_standalone")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
COLLECTION_NAME = "beit3"

def build_similarity_labels(frame_names, frame_infos, embeddings, threshold=SIMILARITY_THRESHOLD):
    print(f"--- Đang tính toán Cosine Similarity cho {len(frame_names)} keyframes (threshold = {threshold})... ---")
    
    frame_similarity_labels = {}

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized_embeddings = embeddings / norms

    block_size = 1000
    n_frames = len(frame_names)

    for i in range(0, n_frames, block_size):
        end_i = min(i + block_size, n_frames)
        sim_block = np.dot(normalized_embeddings[i:end_i], normalized_embeddings.T)

        for idx_in_block, row in enumerate(sim_block):
            global_idx = i + idx_in_block
            frame_name = frame_names[global_idx]
            info_a = frame_infos[global_idx]

            # Lấy các frame có điểm similarity >= 0.985, trừ chính nó
            match_indices = np.where((row >= threshold) & (np.arange(n_frames) != global_idx))[0]

            if len(match_indices) > 0:
                labels = []
                
                for m_idx in match_indices:
                    info_b = frame_infos[m_idx]

                    # DUP: 2 cảnh giống nhau mà trong 2 video khác nhau (khác video_id)
                    if info_a["video_id"] and info_b["video_id"] and info_a["video_id"] != info_b["video_id"]:
                        if "DUP" not in labels:
                            labels.append("DUP")
                    
                    # REPEAT / REUSE: cảnh A -> cảnh B (khác) -> cảnh A (cùng video, nhưng cách xa nhau)
                    # Ở đây dùng logic: Gap frame >= 100 frame
                    if info_a["video_id"] == info_b["video_id"] and info_a["frame_id"] is not None and info_b["frame_id"] is not None:
                        if abs(info_a["frame_id"] - info_b["frame_id"]) >= 100:
                            # Codebase hiện tại dùng REUSE để hiển thị nhãn
                            if "REUSE" not in labels:
                                labels.append("REUSE")

                if labels:
                    frame_similarity_labels[frame_name] = labels

        print(f"Processed {end_i}/{n_frames} frames", end='\r')
    print("\nCalculations complete.")

    return frame_similarity_labels

def main():
    try:
        from pymilvus import MilvusClient
    except ImportError:
        print("[ERROR] Please install pymilvus: pip install pymilvus")
        return
        
    print(f"Connecting to Milvus at {MILVUS_HOST}:{MILVUS_PORT}")
    client = MilvusClient(uri=f"http://{MILVUS_HOST}:{MILVUS_PORT}")
    
    print(f"Iterating collection '{COLLECTION_NAME}' (This might take a few minutes...)")
    if not client.has_collection(COLLECTION_NAME):
        print(f"[ERROR] Collection {COLLECTION_NAME} not found.")
        return

    # Khởi tạo iterator API (chỉ dùng cho pymilvus hiện đại)
    res_iter = client.query_iterator(
        collection_name=COLLECTION_NAME,
        output_fields=["vector", "video_id", "frame_id", "other_payload", "file_path"],
        batch_size=5000,
    )
    
    frame_names = []
    frame_infos = []
    embeddings = []
    count = 0

    while True:
        try:
            batch = res_iter.next()
            if not batch:
                break
            for hit in batch:
                payload = hit.get("other_payload", {})
                frame_name = payload.get("frame_name")
                if not frame_name:
                    file_path = hit.get("file_path", "")
                    if file_path:
                        frame_name = os.path.basename(file_path)
                    else:
                        continue
                
                vec = hit.get("vector")
                if vec is None:
                    continue
                    
                frame_names.append(frame_name)
                frame_infos.append({
                    "video_id": hit.get("video_id"), 
                    "frame_id": hit.get("frame_id")
                })
                embeddings.append(vec)
                
            count += len(batch)
            print(f"Fetched {count} items...", end='\r')
        except Exception as e:
            if "StopIteration" in str(e) or "Iteration finished" in str(e):
                break
            print(f"\n[Error iterating] {e}")
            break

    print(f"\nTotal loaded: {len(frame_names)} frames")
    if len(frame_names) == 0:
        return
    
    np_embeds = np.array(embeddings, dtype=np.float32)
    
    sim_labels = build_similarity_labels(frame_names, frame_infos, np_embeds, threshold=SIMILARITY_THRESHOLD)
    
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    out_labels = STORAGE_DIR / "frame_similarity_labels_new.json"

    with open(out_labels, "w", encoding="utf-8") as f:
        json.dump({"labels": sim_labels}, f, ensure_ascii=False, indent=2)

    print(f"[THÀNH CÔNG] Đã lưu frame_similarity_labels_new.json vào {STORAGE_DIR}")


if __name__ == "__main__":
    main()
