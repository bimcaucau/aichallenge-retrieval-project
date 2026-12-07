import os
import sys
import re
import glob
import time
import json
import torch
import numpy as np
from tqdm import tqdm
from pymilvus import MilvusClient, DataType


# ======================== SETTING ========================

# Folder chứa IMAGE
INPUT_ROOT_DIR = "/mlcv1/WorkingSpace/Personal/baotg/Research/sumi_retrieve_system/hcmai26/kf_hcmaic26"

# Folder fallback chỉ chứa embeddings .pt
FALLBACK_PT_ROOT_DIR = ("/GuestShare_NAS/WorkingSpace/Personal/nguyenmv/HCMAIC2026/AICHALLENGE_OPENCUBEE_1/maibel/data/embeddings_beit3_traffic")

COLLECTION_NAME = "beit3"

MILVUS_HOST = os.getenv("MILVUS_HOST", "opencubee_milvus_safe")
MILVUS_PORT = int(os.getenv("MILVUS_PORT", "19530"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "500"))


# ======================== HELPER FUNCTIONS ========================

def safe_upsert(client, col_name, batch_data, max_retries=5):
    """
    Upsert dữ liệu vào Milvus với Retry và Sub-batching.
    """

    if not batch_data:
        return 0

    for attempt in range(max_retries):
        try:
            client.upsert(
                collection_name=col_name,
                data=batch_data
            )
            return len(batch_data)

        except Exception as e:
            err_msg = str(e)

            print(
                f"\n⚠️ Warning (Upsert attempt "
                f"{attempt + 1}/{max_retries}): {err_msg}"
            )

            # Nếu batch bị nghẽn Coordinator,
            # tự động chia đôi batch
            if len(batch_data) > 50 and (
                "SegmentIDAllocator" in err_msg
                or "65535" in err_msg
                or "timeout" in err_msg.lower()
            ):
                half = len(batch_data) // 2

                print(
                    f"🔄 Tự động chia nhỏ batch "
                    f"({len(batch_data)} -> "
                    f"{half} & {len(batch_data) - half}) để retry..."
                )

                time.sleep(2)

                part1 = safe_upsert(
                    client,
                    col_name,
                    batch_data[:half],
                    max_retries
                )

                part2 = safe_upsert(
                    client,
                    col_name,
                    batch_data[half:],
                    max_retries
                )

                return part1 + part2

            if attempt < max_retries - 1:
                wait_time = 3 * (attempt + 1)

                print(
                    f"⏳ Tạm dừng {wait_time}s "
                    f"cho Milvus giải phóng tài nguyên..."
                )

                time.sleep(wait_time)

            else:
                raise e

    return 0


def fetch_existing_ids(client, col_name):
    """
    Quét primary key 'id' và 'video_id' đã có trong Milvus để RESUME.
    """

    print(
        f"🔍 Quét danh sách dữ liệu hiện có trong "
        f"Collection '{col_name}' để RESUME..."
    )

    existing_ids = set()
    existing_videos = set()

    if not client.has_collection(collection_name=col_name):
        return existing_ids, existing_videos

    try:
        res_iter = client.query_iterator(
            collection_name=col_name,
            output_fields=["id", "video_id"],
            batch_size=5000
        )

        while True:
            try:
                batch = res_iter.next()

                if not batch:
                    break

                for hit in batch:
                    if "id" in hit:
                        existing_ids.add(hit["id"])

                    if "video_id" in hit:
                        existing_videos.add(hit["video_id"])

                print(
                    f"   -> Đã quét {len(existing_ids)} frame IDs "
                    f"({len(existing_videos)} videos)...",
                    end="\r"
                )

            except Exception as e:
                if (
                    "StopIteration" in str(e)
                    or "Iteration finished" in str(e)
                ):
                    break

                print(
                    f"\n⚠️ Kết thúc quét dữ liệu cũ: {e}"
                )
                break

        print(
            f"\n✅ Tổng số entities đã có sẵn trên Milvus: "
            f"{len(existing_ids)} frames "
            f"({len(existing_videos)} videos)"
        )

    except Exception as e:
        print(
            f"\n⚠️ Không thể lấy danh sách ID cũ ({e}). "
            f"Sẽ tiến hành upsert đè bình thường."
        )

    return existing_ids, existing_videos


def parse_frame_info(video_dir_name, item_key, full_img_path=""):
    """
    Parse video_id, shot_id, frame_id, formatted_id, frame_name.

    Ví dụ:
      shot_0001_frame_000000.webp
      trong folder L21_V001

      => formatted_id: L21_V001_0001_000000
      => video_id: L21_V001
      => shot_id: 1
      => frame_id: 0
    """

    stem = os.path.splitext(
        os.path.basename(str(item_key))
    )[0]

    # Pattern 1:
    # shot_XXXX_frame_YYYYYY
    m_shot = re.search(
        r"shot_(\d+)_frame_(\d+)",
        stem,
        re.IGNORECASE
    )

    if m_shot:
        shot_str = m_shot.group(1)
        frame_str = m_shot.group(2)

        shot_id = int(shot_str)
        frame_id = int(frame_str)

        formatted_id = (
            f"{video_dir_name}_{shot_str}_{frame_str}"
        )

        frame_name = f"{formatted_id}.webp"

        return (
            formatted_id,
            video_dir_name,
            shot_id,
            frame_id,
            frame_name
        )

    # Pattern 2:
    # VIDEOID_XXXX_YYYYYY
    m_full = re.search(
        r"^(.*)_(\d+)_(\d+)$",
        stem
    )

    if m_full:
        vid_part = m_full.group(1)
        shot_str = m_full.group(2)
        frame_str = m_full.group(3)

        shot_id = int(shot_str)
        frame_id = int(frame_str)

        formatted_id = (
            f"{vid_part}_{shot_str}_{frame_str}"
        )

        frame_name = f"{formatted_id}.webp"

        return (
            formatted_id,
            vid_part,
            shot_id,
            frame_id,
            frame_name
        )

    # Fallback
    formatted_id = (
        f"{video_dir_name}_{stem}"
    )

    frame_name = f"{formatted_id}.webp"

    return (
        formatted_id,
        video_dir_name,
        0,
        0,
        frame_name
    )


def load_pt_embeddings(pt_path, video_dir_path):
    """
    Load embeddings_beit3.pt.

    Hỗ trợ các format:
      1. {
           "embeddings": ...,
           "filenames": ...
         }

      2. {
           filename: vector
         }

      3. [
           (filename, vector),
           ...
         ]

      4. Tensor / ndarray:
         Khi chỉ có tensor thì mapping vector
         theo thứ tự sorted ảnh trong video_dir_path.
    """

    data = torch.load(
        pt_path,
        map_location="cpu"
    )

    items = []

    # --------------------------------------------------
    # FORMAT 1 / 2: DICT
    # --------------------------------------------------

    if isinstance(data, dict):

        if (
            "embeddings" in data
            and (
                "filenames" in data
                or "keys" in data
            )
        ):
            embeds = data["embeddings"]

            names = data.get(
                "filenames",
                data.get("keys")
            )

            if torch.is_tensor(embeds):
                embeds = embeds.numpy()

            for name, vec in zip(names, embeds):

                v_list = (
                    vec.tolist()
                    if isinstance(
                        vec,
                        (np.ndarray, torch.Tensor)
                    )
                    else list(vec)
                )

                items.append({
                    "key": name,
                    "vector": v_list
                })

        else:

            for key, vec in data.items():

                if torch.is_tensor(vec):
                    vec = vec.numpy()

                v_list = (
                    vec.tolist()
                    if isinstance(
                        vec,
                        (np.ndarray, torch.Tensor)
                    )
                    else list(vec)
                )

                items.append({
                    "key": key,
                    "vector": v_list
                })

    # --------------------------------------------------
    # FORMAT 3: LIST / TUPLE
    # --------------------------------------------------

    elif isinstance(data, (list, tuple)):

        for entry in data:

            if (
                isinstance(entry, (list, tuple))
                and len(entry) == 2
            ):
                key, vec = entry

                if torch.is_tensor(vec):
                    vec = vec.numpy()

                v_list = (
                    vec.tolist()
                    if isinstance(
                        vec,
                        (np.ndarray, torch.Tensor)
                    )
                    else list(vec)
                )

                items.append({
                    "key": key,
                    "vector": v_list
                })

    # --------------------------------------------------
    # FORMAT 4: TENSOR / NUMPY
    # --------------------------------------------------

    elif (
        torch.is_tensor(data)
        or isinstance(data, np.ndarray)
    ):

        if torch.is_tensor(data):
            data = data.numpy()

        valid_exts = {
            ".webp",
            ".jpg",
            ".png",
            ".jpeg"
        }

        img_files = sorted([
            f
            for f in os.listdir(video_dir_path)
            if os.path.splitext(f)[1].lower()
            in valid_exts
        ])

        for idx, vec in enumerate(data):

            if idx < len(img_files):
                key = img_files[idx]
            else:
                key = f"frame_{idx:06d}"

            v_list = (
                vec.tolist()
                if isinstance(vec, np.ndarray)
                else list(vec)
            )

            items.append({
                "key": key,
                "vector": v_list
            })

    return items


def find_pt_for_video(video_dir_path):
    """
    Tìm embeddings_beit3.pt cho một video folder.

    Priority:

    1. PT ngay trong folder ảnh:
       INPUT_ROOT_DIR/<video>/embeddings_beit3.pt

    2. Nếu không có:
       FALLBACK_PT_ROOT_DIR/<video>/embeddings_beit3.pt

    Return:
        pt_path hoặc None
    """

    video_dir_name = os.path.basename(
        os.path.normpath(video_dir_path)
    )

    # --------------------------------------------------
    # PRIORITY 1:
    # PT nằm cùng folder với ảnh
    # --------------------------------------------------

    local_pt = os.path.join(
        video_dir_path,
        "embeddings_beit3.pt"
    )

    if os.path.isfile(local_pt):
        return local_pt

    # --------------------------------------------------
    # PRIORITY 2:
    # PT nằm ở fallback directory
    # --------------------------------------------------

    fallback_pt = os.path.join(
        FALLBACK_PT_ROOT_DIR,
        video_dir_name,
        "embeddings_beit3.pt"
    )

    if os.path.isfile(fallback_pt):
        return fallback_pt

    # --------------------------------------------------
    # Không tìm thấy
    # --------------------------------------------------

    return None


def get_video_dirs(root_dir):
    """
    Lấy tất cả folder video bên trong INPUT_ROOT_DIR.

    Chỉ xử lý folder có chứa ảnh.
    """

    valid_exts = {
        ".webp",
        ".jpg",
        ".jpeg",
        ".png"
    }

    video_dirs = []

    for root, dirs, files in os.walk(root_dir):

        has_image = any(
            os.path.splitext(f)[1].lower()
            in valid_exts
            for f in files
        )

        if has_image:
            video_dirs.append(root)

    return sorted(video_dirs)


def init_milvus_collection(
    client,
    col_name,
    sample_dim=1024
):
    """
    Tạo Collection nếu chưa có.
    KHÔNG DROP COLLECTION.
    """

    if client.has_collection(
        collection_name=col_name
    ):
        print(
            f"⏩ Collection '{col_name}' already exists "
            f"in Milvus. (WILL NOT DROP COLLECTION)"
        )
        return

    print(
        f"🆕 Creating collection '{col_name}' "
        f"on Milvus..."
    )

    schema = client.create_schema(
        auto_id=False,
        enable_dynamic_field=False
    )

    schema.add_field(
        field_name="id",
        datatype=DataType.VARCHAR,
        is_primary=True,
        max_length=150
    )

    schema.add_field(
        field_name="file_path",
        datatype=DataType.VARCHAR,
        max_length=2048
    )

    schema.add_field(
        field_name="video_id",
        datatype=DataType.VARCHAR,
        max_length=256
    )

    schema.add_field(
        field_name="shot_id",
        datatype=DataType.INT64
    )

    schema.add_field(
        field_name="frame_id",
        datatype=DataType.INT64
    )

    schema.add_field(
        field_name="other_payload",
        datatype=DataType.JSON
    )

    schema.add_field(
        field_name="vector",
        datatype=DataType.FLOAT_VECTOR,
        dim=sample_dim
    )

    index_params = client.prepare_index_params()

    index_params.add_index(
        field_name="vector",
        index_type="HNSW",
        metric_type="COSINE",
        params={
            "M": 16,
            "efConstruction": 256
        }
    )

    client.create_collection(
        collection_name=col_name,
        schema=schema,
        index_params=index_params
    )

    print(
        "✅ Collection and Index created successfully!"
    )


# ======================== MAIN EXECUTION ========================

def main():

    print("=" * 70)
    print(
        "🚀 PUSH BEIT3 EMBEDDINGS TO MILVUS "
        "(IMAGE ROOT + FALLBACK PT)"
    )
    print("=" * 70)

    print(
        f"📁 Image root:\n"
        f"   {INPUT_ROOT_DIR}"
    )

    print(
        f"📦 Fallback PT root:\n"
        f"   {FALLBACK_PT_ROOT_DIR}"
    )

    # --------------------------------------------------
    # CONNECT MILVUS
    # --------------------------------------------------

    uri = (
        f"http://{MILVUS_HOST}:{MILVUS_PORT}"
    )

    print(
        f"🔌 Connecting to Milvus at {uri}..."
    )

    client = MilvusClient(uri=uri)

    print(
        "✅ Connected to MilvusClient!"
    )

    # --------------------------------------------------
    # 1. SCAN VIDEO FOLDERS
    # --------------------------------------------------

    video_dirs = get_video_dirs(
        INPUT_ROOT_DIR
    )

    print(
        f"\n🔍 Found {len(video_dirs)} "
        f"video/image folders."
    )

    if not video_dirs:
        print(
            "⚠️ No image folders found. Exiting."
        )
        return

    # --------------------------------------------------
    # 2. MATCH PT
    # --------------------------------------------------

    video_pt_pairs = []

    local_pt_count = 0
    fallback_pt_count = 0
    missing_pt_count = 0

    print(
        "\n🔎 Matching embeddings_beit3.pt..."
    )

    for video_dir in video_dirs:

        video_name = os.path.basename(
            os.path.normpath(video_dir)
        )

        local_pt = os.path.join(
            video_dir,
            "embeddings_beit3.pt"
        )

        fallback_pt = os.path.join(
            FALLBACK_PT_ROOT_DIR,
            video_name,
            "embeddings_beit3.pt"
        )

        if os.path.isfile(local_pt):

            pt_path = local_pt
            local_pt_count += 1

            source = "LOCAL"

        elif os.path.isfile(fallback_pt):

            pt_path = fallback_pt
            fallback_pt_count += 1

            source = "FALLBACK"

        else:

            pt_path = None
            missing_pt_count += 1

            source = "MISSING"

        if pt_path is not None:

            video_pt_pairs.append(
                (
                    video_dir,
                    pt_path,
                    source
                )
            )

        else:

            print(
                f"⚠️ No PT: {video_name}"
            )

    print(
        "\n📊 PT matching summary:"
    )

    print(
        f"   ├─ Local PT    : {local_pt_count}"
    )

    print(
        f"   ├─ Fallback PT : {fallback_pt_count}"
    )

    print(
        f"   ├─ Missing PT  : {missing_pt_count}"
    )

    print(
        f"   └─ Total usable: {len(video_pt_pairs)}"
    )

    if not video_pt_pairs:

        print(
            "⚠️ No usable embeddings found. Exiting."
        )

        return

    # --------------------------------------------------
    # 3. SAMPLE DIM
    # --------------------------------------------------

    sample_dim = 1024

    try:

        sample_video_dir, sample_pt, sample_source = (
            video_pt_pairs[0]
        )

        sample_items = load_pt_embeddings(
            sample_pt,
            sample_video_dir
        )

        if (
            sample_items
            and "vector" in sample_items[0]
        ):

            sample_dim = len(
                sample_items[0]["vector"]
            )

            print(
                f"\n📏 Detected BEiT3 "
                f"embedding dimension: {sample_dim}"
            )

    except Exception as e:

        print(
            f"⚠️ Could not inspect sample "
            f"dimension: {e}. "
            f"Defaulting to 1024."
        )

    # --------------------------------------------------
    # 4. INIT COLLECTION
    # --------------------------------------------------

    init_milvus_collection(
        client,
        COLLECTION_NAME,
        sample_dim=sample_dim
    )

    # --------------------------------------------------
    # 5. RESUME
    # --------------------------------------------------

    existing_ids, existing_videos = (
        fetch_existing_ids(
            client,
            COLLECTION_NAME
        )
    )

    total_inserted = 0
    total_skipped = 0
    total_failed = 0

    start_time = time.time()

    batch_data = []

    # --------------------------------------------------
    # 6. PROCESS
    # --------------------------------------------------

    print(
        "\n📦 Processing and upserting embeddings..."
    )

    for (
        video_dir_path,
        pt_path,
        pt_source
    ) in tqdm(
        video_pt_pairs,
        desc="Pushing folders",
        unit="folder"
    ):

        video_dir_name = os.path.basename(
            os.path.normpath(video_dir_path)
        )

        print(
            f"\n📁 {video_dir_name}"
            f" | PT source: {pt_source}"
        )

        try:

            items = load_pt_embeddings(
                pt_path,
                video_dir_path
            )

        except Exception as e:

            print(
                f"❌ Error loading {pt_path}: "
                f"{e}"
            )

            total_failed += 1

            continue

        if not items:

            print(
                f"⚠️ No embeddings found in "
                f"{pt_path}"
            )

            continue

        # --------------------------------------------------
        # CHECK EXISTING
        # --------------------------------------------------

        folder_items_to_push = []

        for item in items:

            raw_key = item["key"]

            (
                formatted_id,
                video_id,
                shot_id,
                frame_id,
                frame_name
            ) = parse_frame_info(
                video_dir_name,
                raw_key,
                pt_path
            )

            if formatted_id in existing_ids:

                total_skipped += 1

                continue

            folder_items_to_push.append(
                (
                    item,
                    formatted_id,
                    video_id,
                    shot_id,
                    frame_id,
                    frame_name
                )
            )

        # --------------------------------------------------
        # PUSH NEW ITEMS
        # --------------------------------------------------

        for (
            item,
            formatted_id,
            video_id,
            shot_id,
            frame_id,
            frame_name
        ) in folder_items_to_push:

            raw_key = item["key"]

            vector_data = item["vector"]

            # ----------------------------------------------
            # IMPORTANT:
            # ẢNH LUÔN lấy từ INPUT_ROOT_DIR,
            # KHÔNG lấy từ FALLBACK_PT_ROOT_DIR.
            # ----------------------------------------------

            img_filename = (
                f"shot_{shot_id:04d}_"
                f"frame_{frame_id:06d}.webp"
            )

            img_full_path = os.path.join(
                video_dir_path,
                img_filename
            )

            # Nếu không tồn tại theo pattern
            # shot_xxxx_frame_xxxxxx.webp
            # thì thử raw_key.

            if not os.path.exists(img_full_path):

                raw_key_path = os.path.join(
                    video_dir_path,
                    str(raw_key)
                )

                if os.path.exists(raw_key_path):
                    img_full_path = raw_key_path

            row = {
                "id": formatted_id,

                "file_path": img_full_path,

                "video_id": video_id,

                "shot_id": shot_id,

                "frame_id": frame_id,

                "other_payload": {
                    "frame_name": frame_name,
                    "video_id": video_id,
                    "shot_id": shot_id,
                    "frame_id": frame_id,
                    "embedding_source": pt_source
                },

                "vector": vector_data
            }

            batch_data.append(row)

            # Update set ngay lập tức
            # để tránh duplicate trong batch hiện tại.
            existing_ids.add(formatted_id)

            if len(batch_data) >= BATCH_SIZE:

                inserted_count = safe_upsert(
                    client,
                    COLLECTION_NAME,
                    batch_data
                )

                total_inserted += inserted_count

                batch_data = []

    # --------------------------------------------------
    # 7. FINAL BATCH
    # --------------------------------------------------

    if batch_data:

        inserted_count = safe_upsert(
            client,
            COLLECTION_NAME,
            batch_data
        )

        total_inserted += inserted_count

        batch_data = []

    # --------------------------------------------------
    # 8. SUMMARY
    # --------------------------------------------------

    elapsed = round(
        time.time() - start_time,
        2
    )

    print("\n" + "=" * 70)

    print(
        f"🎉 COMPLETED SUCCESSFULLY IN {elapsed}s!"
    )

    print(
        f"⏩ Total frames skipped "
        f"(already in Milvus): {total_skipped}"
    )

    print(
        f"✅ Total new frames upserted "
        f"this run: {total_inserted}"
    )

    print(
        f"⚠️ Folders failed: {total_failed}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()

