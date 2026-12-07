import unittest

from backend.api.media import build_webvtt


class VideoSubtitleTests(unittest.TestCase):
    def test_build_webvtt_preserves_words_and_timestamps(self):
        subtitle = build_webvtt([
            {"start": 4.58, "end": 4.96, "word": "chào"},
            {"start": 4.96, "end": 5.06, "word": " mừng"},
            {"start": 5.06, "end": 5.22, "word": " quý"},
            {"start": 5.22, "end": 5.36, "word": " vị"},
            {"start": 5.36, "end": 5.54, "word": "!"},
        ])

        self.assertIn("WEBVTT", subtitle)
        self.assertIn("00:00:04.580 --> 00:00:05.540", subtitle)
        self.assertIn("chào mừng quý vị!", subtitle)
