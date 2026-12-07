#!/usr/bin/env python3
"""Reconcile dropped_frames.json with search indexes.

Dry run by default. Use --execute only after reviewing the reported matches.
The command is idempotent: successful indexes are recorded in the registry,
and failed or interrupted indexes remain protected by query-time filtering.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.core.config import (  # noqa: E402
    MEILISEARCH_HOST, MILVUS_HOST, MILVUS_PORT, QDRANT_HOST, QDRANT_PORT,
    VECTOR_DATABASE,
)
from backend.services.dropped_frames import (  # noqa: E402
    dropped_frame_names, mark_frames_removed, pending_dropped_frame_names,
)
from backend.services.index_deletion import (  # noqa: E402
    remove_from_meili, remove_from_milvus, remove_from_qdrant,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Actually delete entities and mark completed indexes")
    parser.add_argument("--frame", help="Only process this exact frame name; it must be in the registry")
    parser.add_argument("--vector", choices=("milvus", "qdrant", "none"), default=VECTOR_DATABASE)
    parser.add_argument("--skip-meili", action="store_true")
    parser.add_argument("--report", type=Path, help="Write a JSON preview/report with the matching Milvus IDs")
    args = parser.parse_args()

    registered = dropped_frame_names()
    if args.frame and args.frame not in registered:
        parser.error("--frame must already be recorded in dropped_frames.json")
    selected = {args.frame} if args.frame else set(registered)
    report: dict = {"execute": args.execute, "selected_frames": len(selected)}

    if args.vector != "none":
        names = selected & pending_dropped_frame_names(args.vector)
        print(f"{args.vector}: {len(names)} pending frames", flush=True)
        if names:
            if args.vector == "milvus":
                from pymilvus import MilvusClient
                client = MilvusClient(uri=f"http://{MILVUS_HOST}:{MILVUS_PORT}")
                try:
                    result = remove_from_milvus(client, names, full_scan=len(names) > 100, execute=args.execute)
                finally:
                    client.close()
                report["milvus"] = result
                for collection, details in result.items():
                    print(f"  {collection}: {len(details['ids'])} IDs, {len(details['matched_names'])} frame names", flush=True)
            else:
                from qdrant_client import QdrantClient
                client = QdrantClient(
                    host=QDRANT_HOST, port=int(os.getenv("QDRANT_PORT", str(QDRANT_PORT))), timeout=3600,
                )
                try:
                    report["qdrant"] = remove_from_qdrant(client, names, execute=args.execute)
                finally:
                    client.close()
            if args.execute:
                mark_frames_removed(names, args.vector)

    if not args.skip_meili:
        names = selected & pending_dropped_frame_names("meili")
        print(f"meili: {len(names)} pending frames", flush=True)
        if names:
            import meilisearch
            client = meilisearch.Client(MEILISEARCH_HOST)
            report["meili"] = remove_from_meili(client, names, execute=args.execute)
            if args.execute:
                mark_frames_removed(names, "meili")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Report: {args.report}")
    print("Completed" if args.execute else "Dry run only; no index entries deleted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
