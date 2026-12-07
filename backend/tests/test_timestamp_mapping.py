import json
import os
import tempfile
import unittest
from pathlib import Path

from backend.services.timestamp_mapping import (
    clear_timestamp_cache,
    get_frame_timestamp_ms,
    get_frame_timestamps_batch,
    get_video_summary_metadata,
    is_n_video,
    parse_timestamp_data,
    resolve_frame_timestamp,
    resolve_timestamp_file,
)


class TestTimestampMapping(unittest.TestCase):
    def setUp(self):
        clear_timestamp_cache()

    def tearDown(self):
        clear_timestamp_cache()

    def test_is_n_video(self):
        self.assertTrue(is_n_video("N003-V003"))
        self.assertTrue(is_n_video("n003-v003"))
        self.assertTrue(is_n_video("N001_V001"))
        self.assertFalse(is_n_video("L01_V001"))
        self.assertFalse(is_n_video("K01_V001"))
        self.assertFalse(is_n_video(""))
        self.assertFalse(is_n_video(None))

    def test_parse_original_format(self):
        data = {
            "summary": {"total_frames": 3, "duration_sec": 0.12},
            "frames": {
                "0": {"timestamp": 0.2, "timestamp_ms": 200.0},
                "1": {"timestamp": 0.24, "timestamp_ms": 240.0},
                "2": {"timestamp": 0.28, "timestamp_ms": 280.0},
            },
        }
        mapping = parse_timestamp_data(data)
        self.assertEqual(mapping[0], 200)
        self.assertEqual(mapping[1], 240)
        self.assertEqual(mapping[2], 280)

    def test_parse_reorganized_dict_format(self):
        data = {
            "0": 200,
            "1": 240,
            "2": 280,
        }
        mapping = parse_timestamp_data(data)
        self.assertEqual(mapping[0], 200)
        self.assertEqual(mapping[1], 240)
        self.assertEqual(mapping[2], 280)

    def test_parse_reorganized_list_format(self):
        data = [200, 240, 280]
        mapping = parse_timestamp_data(data)
        self.assertEqual(mapping[0], 200)
        self.assertEqual(mapping[1], 240)
        self.assertEqual(mapping[2], 280)

    def test_resolve_frame_timestamp_interpolation(self):
        mapping = {
            0: 200,
            25: 1200,
        }
        # Exact match
        self.assertEqual(resolve_frame_timestamp(mapping, 0), 200)
        self.assertEqual(resolve_frame_timestamp(mapping, 25), 1200)
        # Interpolation midpoint
        self.assertEqual(resolve_frame_timestamp(mapping, 10), 600)
        # Out of bounds before
        self.assertEqual(resolve_frame_timestamp(mapping, -5), 200)
        # Out of bounds after (extrapolate with 25fps = 40ms/frame)
        self.assertEqual(resolve_frame_timestamp(mapping, 26, fallback_fps=25.0), 1240)

    def test_load_n003_v003_if_present(self):
        # N003-V003.json is in workspace root
        res_0 = get_frame_timestamp_ms("N003-V003", 0)
        res_25 = get_frame_timestamp_ms("N003-V003", 25)
        res_100 = get_frame_timestamp_ms("N003-V003", 100)

        self.assertTrue(res_0["is_n_video"])
        self.assertTrue(res_0["mapped"])
        self.assertEqual(res_0["timestamp_ms"], 200)
        self.assertEqual(res_25["timestamp_ms"], 1198)
        self.assertEqual(res_100["timestamp_ms"], 4197)

        # Underscore variant should resolve to the same mapping and return normalized '-' id
        res_under = get_frame_timestamp_ms("N003_V003", 25)
        self.assertEqual(res_under["video_id"], "N003-V003")
        self.assertEqual(res_under["timestamp_ms"], 1198)
        self.assertEqual(res_under["timestamp_ms"], 1198)

        # Batch
        batch = get_frame_timestamps_batch("N003-V003", [0, 25, 100])
        self.assertEqual(batch["timestamps"]["0"], 200)
        self.assertEqual(batch["timestamps"]["25"], 1198)
        self.assertEqual(batch["timestamps"]["100"], 4197)

        # Non-N video fallback
        res_non_n = get_frame_timestamp_ms("L01_V001", 25, fallback_fps=25.0)
        self.assertFalse(res_non_n["is_n_video"])
        self.assertFalse(res_non_n["mapped"])
        self.assertEqual(res_non_n["timestamp_ms"], 1000)


if __name__ == "__main__":
    unittest.main()
