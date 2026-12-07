import os
import glob
import numpy as np
try:
    import torch
except ImportError:
    torch = None

try:
    from pymilvus import MilvusClient
except ImportError:
    MilvusClient = None

INPUT_DIRS = [
    "/GuestShare_NAS/WorkingSpace/Personal/nguyenmv/HCMAIC2026/AICHALLENGE_OPENCUBEE_2/repo/pad/Opencubee2/storage/fgclip2/outgoing/hcmaic26_kf",
    "/workingspace_aiclub/WorkingSpace/Personal/nguyenmv/Opencubee2_HCMAI25/repo/pad/Opencubee_2/storage/fgclip2/outgoing/beit3_096_filtered"
]
COLLECTION_NAME = "fgclip2"
MILVUS_HOST = os.getenv("MILVUS_HOST", "opencubee_milvus_standalone")
MILVUS_PORT = int(os.getenv("MILVUS_PORT", "19530"))

def check_input_files():
    print("=" * 60)
    print("1. CHECKING INPUT FILES AND KEYS")
    print("=" * 60)
    total_files = 0
    sample_keys = []

    for d in INPUT_DIRS:
        print(f"\nChecking dir: {d}")
        if not os.path.exists(d):
            print("  ❌ Directory does not exist!")
            continue
        
        files = []
        for root, _, fs in os.walk(d):
            for f in fs:
                if f.endswith((".npz", ".pt", ".npy")):
                    files.append(os.path.join(root, f))
        
        print(f"  Found {len(files)} shard files.")
        total_files += len(files)

        for f in files[:5]: # Inspect first 5 files
            ext = os.path.splitext(f)[1].lower()
            fname = os.path.basename(f)
            parent_dir = os.path.basename(os.path.dirname(f))
            print(f"  - File: {fname} (Parent dir: {parent_dir})")
            if ext == ".npz":
                try:
                    data = np.load(f, allow_pickle=True)
                    print(f"    Arrays in npz: {data.files}")
                    for k in data.files:
                        arr = data[k]
                        print(f"      Key '{k}': shape={arr.shape}, dtype={arr.dtype}")
                        if arr.ndim == 1 and len(arr) > 0:
                            k_sample = arr[0]
                            if isinstance(k_sample, bytes):
                                k_sample = k_sample.decode('utf-8')
                            sample_keys.append((fname, parent_dir, str(k_sample)))
                except Exception as e:
                    print(f"    ❌ Error reading npz: {e}")
            elif ext == ".pt":
                if torch is None:
                    print("    ⚠️ PyTorch not installed, skipping .pt inspection")
                    continue
                try:
                    data = torch.load(f, map_location="cpu")
                    if isinstance(data, dict):
                        print(f"    Keys in pt dict: {list(data.keys())[:5]} (total {len(data)})")
                        first_k = list(data.keys())[0]
                        sample_keys.append((fname, parent_dir, str(first_k)))
                except Exception as e:
                    print(f"    ❌ Error reading pt: {e}")
            elif ext == ".npy":
                try:
                    data = np.load(f, allow_pickle=True)
                    print(f"    npy info: shape={getattr(data, 'shape', 'N/A')}, dtype={getattr(data, 'dtype', 'N/A')}")
                    if getattr(data, "dtype", None) == object and getattr(data, "ndim", None) == 0:
                        dict_data = data.item()
                        if isinstance(dict_data, dict):
                            print(f"    Dict keys in npy: {list(dict_data.keys())[:5]} (total {len(dict_data)})")
                            sample_keys.append((fname, parent_dir, str(list(dict_data.keys())[0])))
                    elif isinstance(data, np.ndarray):
                        sample_keys.append((fname, parent_dir, os.path.splitext(fname)[0]))
                except Exception as e:
                    print(f"    ❌ Error reading npy: {e}")

    print("\n--- Sample Keys Found in Input Files ---")
    for fname, parent_dir, sample_k in sample_keys[:10]:
        print(f"  File: {fname} | Parent: {parent_dir} | Sample Key: {sample_k}")

def check_milvus_status():
    print("\n" + "=" * 60)
    print("2. CHECKING MILVUS COLLECTION & INDEX STATUS")
    print("=" * 60)
    if MilvusClient is None:
        print("⚠️ pymilvus is not installed in current environment.")
        return
    uri = f"http://{MILVUS_HOST}:{MILVUS_PORT}"
    try:
        client = MilvusClient(uri=uri)
        print(f"✅ Connected to Milvus at {uri}")
    except Exception as e:
        print(f"❌ Failed to connect to Milvus: {e}")
        return

    if not client.has_collection(COLLECTION_NAME):
        print(f"❌ Collection '{COLLECTION_NAME}' does not exist!")
        return

    # Check flush & entity count
    print(f"Flush collection '{COLLECTION_NAME}'...")
    try:
        client.flush(COLLECTION_NAME)
        print("✅ Flush completed.")
    except Exception as e:
        print(f"⚠️ Flush error: {e}")

    stats = client.get_collection_stats(COLLECTION_NAME)
    print(f"Collection Stats: {stats}")

    indexes = client.list_indexes(COLLECTION_NAME)
    print(f"Indexes on '{COLLECTION_NAME}': {indexes}")

    # Sample query from Milvus
    try:
        res = client.query(
            collection_name=COLLECTION_NAME,
            filter="id != ''",
            output_fields=["id", "video_id", "shot_id", "frame_id", "file_path"],
            limit=5
        )
        print("\n--- Sample 5 Entities in Milvus ---")
        for r in res:
            print(r)
    except Exception as e:
        print(f"⚠️ Query sample error: {e}")

if __name__ == "__main__":
    check_input_files()
    check_milvus_status()
