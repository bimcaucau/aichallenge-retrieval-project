import os
import argparse
from pymilvus import MilvusClient

# ======================== CONFIG ========================
MILVUS_HOST = os.getenv("MILVUS_HOST", "opencubee_milvus_standalone")
MILVUS_PORT = int(os.getenv("MILVUS_PORT", "19530"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "fgclip2")

def check_video_s_entity(col_name, video_id_prefix="L"):
    uri = f"http://{MILVUS_HOST}:{MILVUS_PORT}"
    print(f"🔌 Connecting to Milvus at {uri}...")
    client = MilvusClient(uri=uri)

    if not client.has_collection(collection_name=col_name):
        print(f"❌ Collection '{col_name}' does not exist.")
        return

    print(f"🔍 Querying 1 entity for video starting with '{video_id_prefix}' in collection '{col_name}'...")
    
    # Query entity where video_id LIKE 'S%' (or video_id startswith S)
    try:
        res = client.query(
            collection_name=col_name,
            filter=f'video_id like "{video_id_prefix}%"',
            output_fields=["id", "file_path", "video_id", "shot_id", "frame_id", "other_payload", "vector"],
            limit=1
        )
    except Exception as e:
        print(f"⚠️ Filter query error ({e}), trying generic query limit=10...")
        res = client.query(
            collection_name=col_name,
            filter="",
            output_fields=["id", "file_path", "video_id", "shot_id", "frame_id", "other_payload", "vector"],
            limit=50
        )
        res = [r for r in res if str(r.get("video_id", "")).startswith(video_id_prefix)][:1]

    if not res:
        print(f"⚠️ No entities found matching video_id starting with '{video_id_prefix}'.")
        return

    item = res[0]
    vec = item.get("vector", [])

    print("=" * 60)
    print("📌 SAMPLE ENTITY DETAILS:")
    print("=" * 60)
    print(f"  • Primary ID (id):      {item.get('id')}")
    print(f"  • Video ID (video_id):  {item.get('video_id')}")
    print(f"  • Shot ID (shot_id):    {item.get('shot_id')}")
    print(f"  • Frame ID (frame_id):  {item.get('frame_id')}")
    print(f"  • File Path:            {item.get('file_path')}")
    print(f"  • Other Payload (JSON): {item.get('other_payload')}")
    print(f"  • Vector Shape/Dim:     {len(vec)} floats")
    print(f"  • Vector Sample (first 5): {vec[:5]}")
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check 1 entity of video S in Milvus")
    parser.add_argument("--collection", type=str, default=COLLECTION_NAME, help="Collection name (e.g. fgclip2, beit3)")
    parser.add_argument("--prefix", type=str, default="N", help="Video ID prefix (e.g. S, S01, S01-V005)")
    args = parser.parse_args()

    check_video_s_entity(col_name=args.collection, video_id_prefix=args.prefix)
