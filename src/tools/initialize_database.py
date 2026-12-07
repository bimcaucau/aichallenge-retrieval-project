#!/usr/bin/env python3
"""
Initialize Qdrant collections and payload schemas for Opencubee2.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

# Collection configuration schema
COLLECTIONS_CONFIG: Dict[str, Dict[str, Any]] = {
    "bge": {
        "size": 768,
        "distance": qmodels.Distance.COSINE,
        "description": "BGE-vl-large embedding collection",
    },
    "beit3": {
        "size": 1024,
        "distance": qmodels.Distance.COSINE,
        "description": "BEiT-3 global embedding collection",
    },
    "beit3_spatial": {
        "size": 1024,
        "distance": qmodels.Distance.COSINE,
        "description": "BEiT-3 spatial patch embedding collection",
    },
    "fgclip2": {
        "size": 1024,
        "distance": qmodels.Distance.COSINE,
        "description": "FG-CLIP 2 embedding collection",
    },
    "asr": {
        "size": 1024,
        "distance": qmodels.Distance.COSINE,
        "description": "Qwen3 ASR text embedding collection",
    },
}

PAYLOAD_INDEXES = [
    ("frame_name", qmodels.PayloadSchemaType.KEYWORD),
    ("video_id", qmodels.PayloadSchemaType.KEYWORD),
    ("shot_id", qmodels.PayloadSchemaType.INTEGER),
    ("frame_id", qmodels.PayloadSchemaType.INTEGER),
]


def collection_exists(client: QdrantClient, name: str) -> bool:
    try:
        client.get_collection(name)
        return True
    except Exception:
        return False


def ensure_collection(client: QdrantClient, name: str, config: Dict[str, Any], recreate: bool = False) -> None:
    size = config["size"]
    distance = config["distance"]
    exists = collection_exists(client, name)

    if exists and recreate:
        print(f"--- Recreating collection '{name}' ---", flush=True)
        client.delete_collection(name)
        exists = False

    if not exists:
        print(f"--- Creating collection '{name}' (dim={size}, distance={distance.name}) ---", flush=True)
        client.create_collection(
            collection_name=name,
            vectors_config=qmodels.VectorParams(
                size=size,
                distance=distance,
            ),
        )
    else:
        print(f"--- Collection '{name}' already exists. Skipping creation. ---", flush=True)

    # Create payload indexes if not present
    for field_name, field_schema in PAYLOAD_INDEXES:
        try:
            client.create_payload_index(
                collection_name=name,
                field_name=field_name,
                field_schema=field_schema,
            )
            print(f"    Indexed payload field: '{field_name}' ({field_schema.name})", flush=True)
        except Exception as e:
            # Index might already exist
            print(f"    Payload field '{field_name}' index check/create notice: {e}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize empty Qdrant collections with schemas.")
    parser.add_argument("--host", default=os.getenv("QDRANT_HOST", "localhost"), help="Qdrant host")
    parser.add_argument("--port", type=int, default=int(os.getenv("QDRANT_PORT", "6333")), help="Qdrant HTTP port")
    parser.add_argument("--recreate", action="store_true", help="Recreate collections if they exist (WIPES DATA)")
    args = parser.parse_args()

    print(f"Connecting to Qdrant at {args.host}:{args.port}...", flush=True)
    client = QdrantClient(host=args.host, port=args.port, timeout=30)

    try:
        collections_info = client.get_collections()
        print(f"Connected successfully. Current collections count: {len(collections_info.collections)}", flush=True)
    except Exception as e:
        print(f"Failed to connect to Qdrant server at {args.host}:{args.port}: {e}", file=sys.stderr, flush=True)
        sys.exit(1)

    print(f"\nInitializing {len(COLLECTIONS_CONFIG)} collections...", flush=True)
    for col_name, col_config in COLLECTIONS_CONFIG.items():
        print(f"\n[Collection: {col_name}] - {col_config['description']}", flush=True)
        ensure_collection(client, col_name, col_config, recreate=args.recreate)

    print("\n--- All Qdrant collections initialized successfully! ---", flush=True)


if __name__ == "__main__":
    main()
