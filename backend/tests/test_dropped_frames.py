import json
import stat
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from backend.services import dropped_frames


class DroppedFramesPermissionsTests(unittest.TestCase):
    def test_registry_stays_readable_after_atomic_update(self):
        with TemporaryDirectory() as directory:
            registry = Path(directory) / "dropped_frames.json"
            with patch.object(dropped_frames, "DROPPED_FRAMES_PATH", registry), patch.object(
                dropped_frames, "_cached_mtime_ns", None
            ), patch.object(dropped_frames, "_cached_frames", {}):
                dropped_frames.record_dropped_frames(
                    [{"frame_name": "A.webp", "score": 1.0}],
                    source_frame_name="A.webp", threshold=0.97, dropped_by="tester",
                )
                self.assertEqual(stat.S_IMODE(registry.stat().st_mode), 0o644)
                self.assertIn("A.webp", dropped_frames.dropped_frame_names())
                self.assertIn("A.webp", dropped_frames.pending_dropped_frame_names("milvus"))
                dropped_frames.mark_frames_removed({"A.webp"}, "milvus")
                self.assertNotIn("A.webp", dropped_frames.pending_dropped_frame_names("milvus"))
                self.assertIn("A.webp", dropped_frames.pending_dropped_frame_names("meili"))
                self.assertIn("A.webp", dropped_frames.dropped_frame_names())

                registry.write_text("{", encoding="utf-8")
                with self.assertRaises(json.JSONDecodeError):
                    dropped_frames.record_dropped_frames(
                        [{"frame_name": "B.webp", "score": 1.0}],
                        source_frame_name="B.webp", threshold=0.97, dropped_by="tester",
                    )
                self.assertEqual(registry.read_text(encoding="utf-8"), "{")
