#!/usr/bin/env python3
"""
Zero-dependency, high-performance LAN video streaming server for OpenCubee2.
Designed to run on a teammate's computer that hosts the full competition videos.

Key Features:
- HTTP 206 Partial Content (Byte Range requests) for instant seeking & zero lag
- Inline streaming headers to prevent browsers from downloading video files
- Full CORS support for cross-origin <video> and canvas frame capture
- O(1) Startup Indexing: Scans the video directory once on startup so playback
  requests require zero directory traversal or filesystem searching
- Multi-threaded (ThreadingHTTPServer) to handle simultaneous team playback
- Smart Interface Detection: Distinguishes physical LAN switch IPs from virtual adapters
  (WSL, Hyper-V, VirtualBox, Radmin VPN) and respects --host
- Subnet Scanner (--scan): Automatically scan the LAN switch to discover your friend's IP
"""

import argparse
import concurrent.futures
import mimetypes
import os
import re
import socket
import sys
import urllib.request
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v"}

# Global in-memory index built once at server startup
# Mapping: normalized_filename -> full Path
VIDEO_FILE_INDEX: Dict[str, Path] = {}
SERVER_ROOT_DIR: Path = Path(".")


def classify_ip(ip: str) -> Tuple[int, str]:
    """
    Classify an IP address and return (priority, label).
    Lower priority number means more preferred for LAN switch connections.
    """
    if ip.startswith("127."):
        return 99, "Loopback (localhost)"
    if ip.startswith("169.254."):
        return 90, "Link-Local / Unconfigured"

    # VirtualBox Host-Only
    if ip.startswith("192.168.56."):
        return 80, "VirtualBox Host-Only (DO NOT USE)"

    # Radmin VPN
    if ip.startswith("26."):
        return 80, "Radmin VPN (DO NOT USE for physical switch)"

    # WSL2 / Hyper-V / Docker virtual switch (172.16.x.x - 172.31.x.x)
    parts = ip.split(".")
    if len(parts) == 4 and parts[0] == "172":
        try:
            second = int(parts[1])
            if 16 <= second <= 31:
                return 70, "WSL2 / Hyper-V Virtual Switch (DO NOT USE)"
        except ValueError:
            pass

    # Physical Ethernet switch / LAN (e.g. 192.168.1.x, 192.168.0.x)
    if ip.startswith("192.168.1.") or ip.startswith("192.168.0."):
        return 1, "Physical Ethernet Switch (RECOMMENDED)"
    if ip.startswith("192.168."):
        return 2, "Local Subnet"
    if ip.startswith("10."):
        return 5, "Private Network (10.x.x.x)"

    return 50, "Other Network Interface"


def get_local_lan_ips() -> List[str]:
    """Find all local IPv4 addresses on all network interfaces."""
    ips = set()

    # Strategy 1: Dummy UDP socket to find default outbound route
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            candidate = s.getsockname()[0]
            if candidate and not candidate.startswith("127."):
                ips.add(candidate)
    except Exception:
        pass

    # Strategy 2: Query all interface addresses from getaddrinfo
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            addr = info[4][0]
            if addr and not addr.startswith("127."):
                ips.add(addr)
    except Exception:
        pass

    # Sort with physical LAN priority first
    return sorted(ips, key=lambda x: (classify_ip(x)[0], x))


def scan_lan_subnet(subnet_arg: Optional[str], port: int = 8000, timeout: float = 0.4) -> List[str]:
    """Scan the local subnet (e.g. 192.168.1.1-254) to discover active video servers."""
    subnet_prefix = None
    if subnet_arg and subnet_arg != "auto":
        clean = subnet_arg.strip().rstrip(".")
        parts = clean.split(".")
        if len(parts) == 3:
            subnet_prefix = clean
        elif len(parts) == 4:
            subnet_prefix = ".".join(parts[:3])

    if not subnet_prefix:
        # Auto-detect best physical subnet
        for ip in get_local_lan_ips():
            priority, _ = classify_ip(ip)
            if priority < 50:
                subnet_prefix = ".".join(ip.split(".")[:3])
                break
        if not subnet_prefix:
            subnet_prefix = "192.168.1"

    print("\n" + "=" * 68)
    print(f"🔍 Scanning LAN switch subnet: {subnet_prefix}.0/24 on port {port}...")
    print("   (Probing all 254 addresses in parallel with fast timeouts)")
    print("=" * 68)

    found_servers: List[Tuple[str, str]] = []
    active_hosts: List[str] = []

    def probe_host(target_ip: str):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(timeout)
                if s.connect_ex((target_ip, port)) == 0:
                    active_hosts.append(target_ip)
                    # Verify HTTP banner
                    try:
                        req = urllib.request.Request(f"http://{target_ip}:{port}/", method="HEAD")
                        with urllib.request.urlopen(req, timeout=1.2) as resp:
                            server_header = resp.headers.get("Server", "HTTP Server")
                            return (target_ip, server_header)
                    except Exception:
                        return (target_ip, "HTTP Port Open")
        except Exception:
            pass
        return None

    ips_to_scan = [f"{subnet_prefix}.{i}" for i in range(1, 255)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as executor:
        for res in executor.map(probe_host, ips_to_scan):
            if res:
                found_servers.append(res)

    print("-" * 68)
    if found_servers:
        print(f"🎉 SUCCESS! Found {len(found_servers)} active video server(s) on the switch:\n")
        for ip, banner in found_servers:
            print(f"  👉 http://{ip}:{port}  [{banner}]")
        best_ip = found_servers[0][0]
        print("\n📋 To connect from this computer, put these lines in your .env:")
        print(f"LAN_VIDEO_IP={best_ip}")
        print(f"LAN_VIDEO_PORT={port}")
        print("LAN_VIDEO_DIR=")
    else:
        print(f"❌ No active video servers found on {subnet_prefix}.0/24:{port}.")
        print("   Troubleshooting:")
        print("   1. Verify your friend has run `python scripts/serve_lan_video.py` on their PC.")
        print("   2. Verify both PCs are plugged into the same switch and have green link LEDs.")
        print("   3. On Windows, verify Windows Defender Firewall permits incoming connections on port " + str(port) + ".")
    print("=" * 68 + "\n")
    return [s[0] for s in found_servers]


def build_video_index(root_dir: Path) -> int:
    """Index all video files once at startup for instant O(1) lookup."""
    global VIDEO_FILE_INDEX, SERVER_ROOT_DIR
    SERVER_ROOT_DIR = root_dir.resolve()
    VIDEO_FILE_INDEX.clear()

    print(f"[Index] Scanning directory once on startup: {SERVER_ROOT_DIR} ...")
    count = 0
    for root, _, files in os.walk(SERVER_ROOT_DIR):
        for f in files:
            path = Path(root) / f
            ext = path.suffix.lower()
            if ext in VIDEO_EXTENSIONS:
                # Key by exact filename: "L01_V001.mp4"
                VIDEO_FILE_INDEX[f] = path
                VIDEO_FILE_INDEX[f.lower()] = path
                # Key by stem without extension: "L01_V001"
                stem = path.stem
                if stem not in VIDEO_FILE_INDEX:
                    VIDEO_FILE_INDEX[stem] = path
                    VIDEO_FILE_INDEX[stem.lower()] = path
                count += 1

    print(f"[Index] Successfully indexed {count} video files. Structure is cached in memory.")
    return count


def resolve_indexed_video(url_path: str) -> Optional[Path]:
    """Resolve an incoming URL path to a video file using the startup index and filesystem."""
    clean_path = unquote(urlparse(url_path).path).lstrip("/")

    # 1. Direct relative filesystem check
    candidate_direct = (SERVER_ROOT_DIR / clean_path).resolve()
    if candidate_direct.is_file() and candidate_direct.is_relative_to(SERVER_ROOT_DIR):
        return candidate_direct

    # 2. Extract basename from request (e.g., "videos/L01/L01_V001.mp4" -> "L01_V001.mp4")
    name = Path(clean_path).name
    if name in VIDEO_FILE_INDEX:
        return VIDEO_FILE_INDEX[name]
    if name.lower() in VIDEO_FILE_INDEX:
        return VIDEO_FILE_INDEX[name.lower()]

    # 3. Check stem if requested without extension
    stem = Path(clean_path).stem
    if stem in VIDEO_FILE_INDEX:
        return VIDEO_FILE_INDEX[stem]
    if stem.lower() in VIDEO_FILE_INDEX:
        return VIDEO_FILE_INDEX[stem.lower()]

    return None


class LanVideoStreamingHandler(SimpleHTTPRequestHandler):
    """HTTP handler with byte-range seeking, inline streaming headers, and CORS."""

    server_version = "OpenCubee2-LAN-Streaming/1.0"

    def end_headers(self) -> None:
        # Enable full CORS for cross-origin browser requests & canvas access
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Range, Content-Type, Accept, Origin")
        self.send_header("Access-Control-Expose-Headers", "Content-Range, Content-Length, Accept-Ranges")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.end_headers()

    def do_HEAD(self) -> None:
        self.handle_media_request(send_body=False)

    def do_GET(self) -> None:
        self.handle_media_request(send_body=True)

    def parse_byte_range(self, range_header: str, file_size: int) -> Optional[Tuple[int, int]]:
        """Parse HTTP 'Range: bytes=start-end' header."""
        match = re.match(r"^bytes=(\d*)-(\d*)$", range_header.strip())
        if not match:
            return None

        start_str, end_str = match.groups()
        if not start_str and not end_str:
            return None

        if start_str and end_str:
            start = int(start_str)
            end = int(end_str)
        elif start_str:
            start = int(start_str)
            end = file_size - 1
        else:
            # Suffix range: bytes=-500
            suffix = int(end_str)
            start = max(0, file_size - suffix)
            end = file_size - 1

        if start < 0 or start >= file_size or end < start:
            return None

        end = min(end, file_size - 1)
        return start, end

    def handle_media_request(self, send_body: bool = True) -> None:
        # Root health check / scanner probe
        if self.path in ("/", ""):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            if send_body:
                self.wfile.write(b"OpenCubee2 LAN Video Streaming Server is running.\n")
            return

        target_file = resolve_indexed_video(self.path)

        if not target_file or not target_file.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, f"Video not found for: {self.path}")
            return

        try:
            file_size = target_file.stat().st_size
        except OSError:
            self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, "Cannot access file")
            return

        mime_type, _ = mimetypes.guess_type(target_file.name)
        if not mime_type or not mime_type.startswith("video/"):
            mime_type = "video/mp4"

        range_header = self.headers.get("Range")
        byte_range = self.parse_byte_range(range_header, file_size) if range_header else None

        if range_header and not byte_range:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{file_size}")
            self.end_headers()
            return

        if byte_range:
            # 206 Partial Content (Seekable streaming)
            start, end = byte_range
            content_length = (end - start) + 1

            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Type", mime_type)
            self.send_header("Content-Disposition", "inline")
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(content_length))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()

            if send_body:
                self.stream_file_chunk(target_file, start, content_length)
        else:
            # 200 OK (Full stream with Accept-Ranges declared)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime_type)
            self.send_header("Content-Disposition", "inline")
            self.send_header("Content-Length", str(file_size))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()

            if send_body:
                self.stream_file_chunk(target_file, 0, file_size)

    def stream_file_chunk(self, file_path: Path, start: int, length: int) -> None:
        """Stream chunks from disk directly to client with a 64KB buffer."""
        chunk_size = 64 * 1024
        remaining = length

        try:
            with file_path.open("rb") as f:
                f.seek(start)
                while remaining > 0:
                    read_bytes = min(remaining, chunk_size)
                    data = f.read(read_bytes)
                    if not data:
                        break
                    self.wfile.write(data)
                    remaining -= len(data)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            pass

    def log_message(self, format_str: str, *args) -> None:
        if args and len(args) >= 2:
            status = str(args[1])
            if status in {"200", "206"}:
                return
        super().log_message(format_str, *args)


def run_server():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="OpenCubee2 High-Speed LAN Video Server")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument("--dir", type=str, default=".", help="Directory containing full videos")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host interface to bind (default: 0.0.0.0)")
    parser.add_argument("--ip", type=str, default=None, help="Explicitly specify the LAN IP to advertise for teammates")
    parser.add_argument("--scan", nargs="?", const="auto", default=None, help="Scan the LAN switch for a running video server (e.g. --scan or --scan 192.168.1)")
    args = parser.parse_args()

    # If --scan mode requested, run subnet discovery and exit
    if args.scan is not None:
        scan_lan_subnet(args.scan, args.port)
        return

    video_dir = Path(args.dir).resolve()
    if not video_dir.exists():
        print(f"Error: Target directory does not exist: {video_dir}")
        return

    # Index directory once at startup
    indexed_count = build_video_index(video_dir)

    bind_host = args.host
    try:
        server_address = (bind_host, args.port)
        httpd = ThreadingHTTPServer(server_address, LanVideoStreamingHandler)
    except OSError as err:
        print(f"[Warning] Could not bind to {bind_host}:{args.port} ({err}). Falling back to 0.0.0.0:{args.port}...")
        server_address = ("0.0.0.0", args.port)
        httpd = ThreadingHTTPServer(server_address, LanVideoStreamingHandler)

    lan_ips = get_local_lan_ips()

    # Determine primary IP:
    # 1. If user explicitly provided --ip, use it!
    # 2. If user explicitly provided --host (and it's not 0.0.0.0), use it!
    # 3. Otherwise pick the top physical LAN interface from our classifier
    if args.ip:
        primary_ip = args.ip
    elif args.host and args.host not in ("0.0.0.0", ""):
        primary_ip = args.host
    elif lan_ips:
        primary_ip = lan_ips[0]
    else:
        primary_ip = "127.0.0.1"

    print("\n" + "=" * 68)
    print("🚀 OpenCubee2 LAN Video Streaming Server is RUNNING!")
    print("=" * 68)
    print(f"📂 Video Directory : {video_dir}")
    print(f"🎬 Indexed Videos   : {indexed_count} files (Structure cached in memory)")
    print(f"🌐 Server Port      : {args.port}")
    print("\n📡 Detected Network Interfaces on this machine:")
    for ip in lan_ips:
        priority, label = classify_ip(ip)
        star = "★ RECOMMENDED" if ip == primary_ip else " " * 13
        print(f"   [{star}] {ip:<16} - {label}")

    print("-" * 68)
    print("📋 Copy & Paste these into your teammates' .env file:")
    print(f"LAN_VIDEO_IP={primary_ip}")
    print(f"LAN_VIDEO_PORT={args.port}")
    print("LAN_VIDEO_DIR=")
    print("=" * 68)
    print("Press Ctrl + C to stop the server.\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping LAN Video Streaming Server...")
        httpd.server_close()


if __name__ == "__main__":
    run_server()
