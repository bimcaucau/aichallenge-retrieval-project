#!/usr/bin/env python3
"""Download FG-CLIP 2 weights into the repo. Run inside Docker, not on the host."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

# Keep in sync with src/scripts/download_models.sh
REPO_ID = "qihoo360/fg-clip2-large"
REVISION = "4d1d5dc35c716902f07c172dbfc23b82a7bc6bf3"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", default="./models/fg-clip2-large")
    args = parser.parse_args()
    local_dir = Path(args.local_dir).resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=REPO_ID,
        revision=REVISION,
        local_dir=str(local_dir),
    )
    weight = local_dir / "model.safetensors"
    if not weight.is_file():
        raise SystemExit(f"Download finished but missing {weight}")
    print(f"OK {weight} size={weight.stat().st_size}")


if __name__ == "__main__":
    main()
