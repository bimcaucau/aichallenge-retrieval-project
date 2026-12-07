#!/usr/bin/env python3
"""
Tool: reorganize_n_timestamps.py
Purpose: Reconstruct and compact N video timestamp JSON files for ultra-fast retrieval.
         Converts large raw metadata JSON files (~1.3MB each) into lightweight mappings:
         id of frame -> timestamp in ms.

Example schema of output:
{
  "0": 200,
  "1": 239,
  "2": 279,
  ...
}

Usage:
  # Reorganize all JSON files in the NAS directory to a 'reorganized' subdirectory:
  python3 scripts/reorganize_n_timestamps.py

  # Custom input and output directories:
  python3 scripts/reorganize_n_timestamps.py -i /path/to/map_timestaps_N -o /path/to/output

  # Overwrite in-place (with optional backup):
  python3 scripts/reorganize_n_timestamps.py --in-place
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Optional, Tuple

DEFAULT_INPUT_DIR = Path("/GuestShare_NAS/WorkingSpace/Personal/nguyennh/map_timestaps_N")


def extract_frame_timestamps(data: dict) -> Dict[str, int]:
    """
    Extract id of frame -> timestamp in ms from original or semi-structured data.
    Keys are sorted numerically.
    """
    mapping = {}
    if not isinstance(data, dict):
        return mapping

    frames = data.get("frames", {})
    if not isinstance(frames, dict):
        # Already flat mapping or other format
        frames = data

    for k, v in frames.items():
        try:
            fid = int(k)
            if isinstance(v, dict):
                ts_ms = v.get("timestamp_ms")
                if ts_ms is None and "timestamp" in v:
                    ts_ms = float(v["timestamp"]) * 1000.0
            elif isinstance(v, (list, tuple)) and v:
                ts_ms = float(v[0]) * 1000.0
            else:
                ts_ms = float(v)

            if ts_ms is not None:
                mapping[fid] = int(round(ts_ms))
        except (ValueError, TypeError):
            continue

    # Return dict with keys sorted by numerical frame id
    return {str(fid): mapping[fid] for fid in sorted(mapping.keys())}


def process_single_file(
    file_path: Path,
    output_path: Path,
    in_place: bool = False,
    compact: bool = True,
    dry_run: bool = False,
    backup: bool = True,
) -> Tuple[str, bool, int, int, str]:
    """
    Process a single JSON file.
    Returns: (filename, success, orig_size, new_size, message)
    """
    filename = file_path.name
    try:
        orig_size = file_path.stat().st_size
        with open(file_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        mapping = extract_frame_timestamps(raw)
        if not mapping:
            return filename, False, orig_size, 0, "No valid frame timestamps found"

        if dry_run:
            sample_json = json.dumps(mapping, separators=(",", ":") if compact else None)
            new_size = len(sample_json.encode("utf-8"))
            return filename, True, orig_size, new_size, f"Dry-run: {len(mapping)} frames"

        output_path.parent.mkdir(parents=True, exist_ok=True)

        if in_place and backup:
            backup_path = file_path.with_suffix(".json.bak")
            if not backup_path.exists():
                file_path.rename(backup_path)
                file_path = backup_path

        temp_target = output_path.with_suffix(".tmp")
        with open(temp_target, "w", encoding="utf-8") as f:
            if compact:
                json.dump(mapping, f, separators=(",", ":"))
            else:
                json.dump(mapping, f, indent=2)

        temp_target.replace(output_path)
        new_size = output_path.stat().st_size
        return filename, True, orig_size, new_size, f"{len(mapping)} frames"

    except Exception as exc:
        return filename, False, 0, 0, f"Error: {exc}"


def main():
    parser = argparse.ArgumentParser(
        description="Reorganize and compress N video timestamp JSON files: frame_id -> timestamp_ms"
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing input JSON files (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save reorganized files (default: input_dir/reorganized)",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite files in-place inside input directory",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not keep .bak files when using --in-place",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Format JSON with indent=2 (default: compact separators)",
    )
    parser.add_argument(
        "--workers",
        "-w",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Number of worker processes for parallel processing",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate without writing files",
    )

    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    if not input_dir.exists():
        alt_path = Path("/GuestShare_NAS/WorkingSpace/Personal/nguyennh/map_timestamps_N")
        if alt_path.exists():
            input_dir = alt_path
        elif (Path(".") / "N003-V003.json").is_file():
            print(f"[INFO] '{input_dir}' not found on local filesystem.")
            print("[INFO] Found N003-V003.json in current directory, defaulting input to '.'")
            input_dir = Path(".").resolve()
        else:
            print(f"[ERROR] Input directory does not exist: {input_dir}")
            sys.exit(1)

    if args.in_place:
        output_dir = input_dir
    elif args.output_dir:
        output_dir = args.output_dir.resolve()
    else:
        output_dir = (input_dir / "reorganized").resolve()

    # Find all JSON files (exclude .bak and already reorganized files)
    all_json_files = [
        p
        for p in input_dir.glob("*.json")
        if not p.name.endswith(".bak") and p.is_file()
    ]

    if not all_json_files:
        print(f"[WARNING] No .json files found in {input_dir}")
        sys.exit(0)

    print("=" * 65)
    print("  N-VIDEO TIMESTAMP REORGANIZATION TOOL")
    print(f"  Input Directory : {input_dir}")
    print(f"  Output Directory: {output_dir}")
    print(f"  Mode            : {'IN-PLACE' if args.in_place else 'SEPARATE FOLDER'}")
    print(f"  Total Files     : {len(all_json_files)}")
    print(f"  Workers         : {args.workers}")
    print(f"  Format          : {'PRETTY (indent=2)' if args.pretty else 'COMPACT (separators)'}")
    if args.dry_run:
        print("  DRY RUN ENABLED : No files will be modified")
    print("=" * 65)

    start_time = time.time()
    total_orig_bytes = 0
    total_new_bytes = 0
    success_count = 0
    fail_count = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                process_single_file,
                fpath,
                output_dir / fpath.name if not args.in_place else fpath,
                in_place=args.in_place,
                compact=not args.pretty,
                dry_run=args.dry_run,
                backup=not args.no_backup,
            ): fpath
            for fpath in all_json_files
        }

        for idx, fut in enumerate(as_completed(futures), 1):
            fname, ok, orig_b, new_b, msg = fut.result()
            if ok:
                success_count += 1
                total_orig_bytes += orig_b
                total_new_bytes += new_b
                saving_pct = (1.0 - new_b / orig_b) * 100 if orig_b else 0
                print(
                    f"[{idx}/{len(all_json_files)}] {fname}: "
                    f"{orig_b / 1024:.1f} KB -> {new_b / 1024:.1f} KB "
                    f"(-{saving_pct:.1f}%) | {msg}"
                )
            else:
                fail_count += 1
                print(f"[{idx}/{len(all_json_files)}] [FAIL] {fname}: {msg}")

    elapsed = time.time() - start_time
    total_saving_pct = (
        (1.0 - total_new_bytes / total_orig_bytes) * 100 if total_orig_bytes else 0
    )

    print("=" * 65)
    print("  COMPLETION SUMMARY")
    print(f"  Processed   : {success_count} succeeded, {fail_count} failed")
    print(
        f"  Total Size  : {total_orig_bytes / (1024 * 1024):.2f} MB -> "
        f"{total_new_bytes / (1024 * 1024):.2f} MB"
    )
    print(f"  Space Saved : {total_saving_pct:.1f}% reduction")
    print(f"  Time Elapsed: {elapsed:.2f} seconds")
    print("=" * 65)


if __name__ == "__main__":
    main()
