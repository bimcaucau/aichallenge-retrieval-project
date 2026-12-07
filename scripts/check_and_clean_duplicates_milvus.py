import os
import sys
import time
import argparse
from collections import defaultdict
from pymilvus import MilvusClient

# ======================== SETTING ========================
MILVUS_HOST = os.getenv("MILVUS_HOST", "opencubee_milvus_standalone")
MILVUS_PORT = int(os.getenv("MILVUS_PORT", "19530"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "fgclip2")

def find_and_clean_duplicates(execute=False):
    uri = f"http://{MILVUS_HOST}:{MILVUS_PORT}"
    print(f"🔌 Connecting to Milvus at {uri}...")
    client = MilvusClient(uri=uri)

    if not client.has_collection(collection_name=COLLECTION_NAME):
        print(f"❌ Collection '{COLLECTION_NAME}' does not exist on Milvus.")
        return

    print(f"🔍 Fetching all items from collection '{COLLECTION_NAME}'...")
    res_iter = client.query_iterator(
        collection_name=COLLECTION_NAME,
        output_fields=["id", "video_id", "shot_id", "frame_id", "other_payload", "file_path"],
        batch_size=5000
    )

    # Group entities by canonical frame key: (video_id, shot_id, frame_id) or frame_name
    key_to_ids = defaultdict(list)
    total_scanned = 0

    while True:
        try:
            batch = res_iter.next()
            if not batch:
                break
            for hit in batch:
                total_scanned += 1
                pk = hit.get("id")
                pl = hit.get("other_payload", {})
                
                # Deduce canonical frame key
                frame_name = pl.get("frame_name")
                if not frame_name:
                    file_path = hit.get("file_path", "")
                    if file_path:
                        frame_name = os.path.basename(file_path)
                    else:
                        vid = hit.get("video_id", "")
                        sid = hit.get("shot_id", 0)
                        fid = hit.get("frame_id", 0)
                        frame_name = f"{vid}_{sid:04d}_{fid:06d}.webp"

                key_to_ids[frame_name].append({
                    "id": pk,
                    "video_id": hit.get("video_id"),
                    "shot_id": hit.get("shot_id"),
                    "frame_id": hit.get("frame_id"),
                    "file_path": hit.get("file_path")
                })
            print(f"   -> Scanned {total_scanned} records...", end="\r")
        except Exception as e:
            if "StopIteration" in str(e) or "Iteration finished" in str(e):
                break
            print(f"\n⚠️ Iterator warning: {e}")
            break

    print(f"\n✅ Total scanned records: {total_scanned}")
    print(f"📊 Total unique keyframes: {len(key_to_ids)}")

    # Detect duplicates
    duplicates_found = 0
    ids_to_delete = []

    for frame_name, records in key_to_ids.items():
        if len(records) > 1:
            duplicates_found += (len(records) - 1)
            # Strategy: Keep the standard formatted ID (e.g., L21_V001_0001_000000)
            # Mark other non-standard or older duplicate IDs for deletion
            records.sort(key=lambda r: 0 if "_" in str(r["id"]) and len(str(r["id"])) >= 15 else 1)
            keep_record = records[0]
            del_records = records[1:]
            
            for r in del_records:
                ids_to_delete.append(r["id"])

    print("=" * 60)
    print(f"🔎 DUPLICATE CHECK SUMMARY:")
    print(f"   - Duplicate items found: {duplicates_found}")
    print(f"   - Primary keys to delete: {len(ids_to_delete)}")

    if duplicates_found == 0:
        print("🎉 No duplicates found! Collection is completely clean.")
        return

    if not execute:
        print("\n⚠️ Running in DRY-RUN mode. No entities were deleted.")
        print("👉 To actually delete duplicate records, run:")
        print("   python check_and_clean_duplicates_milvus.py --execute")
    else:
        print(f"\n🗑️ Deleting {len(ids_to_delete)} duplicate primary keys from Milvus...")
        # Delete in batches of 1000
        batch_size = 1000
        deleted_count = 0
        for i in range(0, len(ids_to_delete), batch_size):
            chunk = ids_to_delete[i:i + batch_size]
            client.delete(
                collection_name=COLLECTION_NAME,
                pks=chunk
            )
            deleted_count += len(chunk)
            print(f"   -> Deleted {deleted_count}/{len(ids_to_delete)} duplicates...", end="\r")

        print(f"\n✅ Successfully deleted {deleted_count} duplicate entities!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check and delete duplicate keyframes in Milvus collection.")
    parser.add_argument("--execute", action="store_true", help="Execute deletion of duplicate IDs")
    args = parser.parse_args()

    find_and_clean_duplicates(execute=args.execute)
