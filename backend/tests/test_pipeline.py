import asyncio
import unittest
from unittest.mock import MagicMock
from backend.core import runtime
from backend.services.multiagent_search import (
    create_checklist,
    extract_artifacts,
    make_canvas,
)
from backend.api.chatbot import pipeline_multiagent_graph


class TestPipeline(unittest.TestCase):
    def test_create_checklist(self):
        async def _run():
            mock_llm = MagicMock()
            mock_response = MagicMock()
            mock_response.content = """
            {
              "checklist": [
                {"id": "c1", "category": "entity", "description": "Người đàn ông áo xanh", "is_mandatory": true, "weight": 1.0},
                {"id": "c2", "category": "action", "description": "Lái xe máy", "is_mandatory": true, "weight": 1.0},
                {"id": "c3", "category": "visual", "description": "Đường mưa", "is_mandatory": false, "weight": 0.5},
                {"id": "c4", "category": "asr", "description": "Lời thoại nhắc đến thời tiết", "is_mandatory": false, "weight": 0.5}
              ]
            }
            """
            mock_llm.ainvoke = MagicMock(return_value=mock_response)
            mock_llm.invoke = MagicMock(return_value=mock_response)

            checklist = await create_checklist("Người đàn ông áo xanh lái xe máy trên đường mưa", llm=mock_llm)
            self.assertEqual(len(checklist), 4)
            self.assertEqual(checklist[0]["id"], "c1")
            self.assertEqual(checklist[0]["category"], "entity")
            self.assertTrue(checklist[0]["is_mandatory"])
            self.assertEqual(checklist[3]["category"], "asr")

        asyncio.run(_run())

    def test_extract_artifacts_with_asr_sentence_and_semantic(self):
        async def _run():
            # Load test mappings
            runtime.load_scene_frame_mapping_json()
            runtime.load_scene_frame_mapping_sentence_level_json()
            runtime.load_frame_context_json()

            sample_candidate = {
                "frame_name": "L21_V001_0004_000338.webp",
                "video_id": "L21_V001",
                "frame_id": 338,
                "fps": 25.0,
            }

            artifacts = await extract_artifacts([sample_candidate])
            self.assertIn("L21_V001_0004_000338.webp", artifacts)

            art = artifacts["L21_V001_0004_000338.webp"]
            self.assertEqual(art["video_id"], "L21_V001")
            self.assertEqual(art["frame_id"], 338)
            self.assertEqual(art["timestamp_sec"], 13.52)

            # Verify asr_sentence_level
            self.assertIsNotNone(art["asr_sentence_level"])
            self.assertIn("sentence_id", art["asr_sentence_level"])
            self.assertTrue(len(art["asr_sentence_level"]["text"]) > 0)
            print("[TEST] asr_sentence_level extracted:", art["asr_sentence_level"])

            # Verify asr_semantic_level
            self.assertIsNotNone(art["asr_semantic_level"])
            self.assertIn("scene_id", art["asr_semantic_level"])
            self.assertTrue(len(art["asr_semantic_level"]["summary"]) > 0)
            print("[TEST] asr_semantic_level extracted:", art["asr_semantic_level"])

        asyncio.run(_run())

    def test_pipeline_graph_structure(self):
        nodes = list(pipeline_multiagent_graph.nodes.keys())
        self.assertIn("checklist_node", nodes)
        self.assertIn("search_node", nodes)
        self.assertIn("select_node", nodes)
        self.assertIn("verify_node", nodes)
        print("[TEST] Pipeline graph nodes:", nodes)

    def test_end_to_end_graph_execution(self):
        async def _run():
            initial_state = {
                "original_query": "Chương trình thời sự 60 giây",
                "search_prompt": "Chương trình thời sự 60 giây",
                "search_models": ["beit3"],
                "translation_mode": "off",
                "frame_limit": 5,
                "checklist": None,
                "candidates": [],
                "canvases": [],
                "selected_candidates": None,
                "artifacts": {},
                "results": [],
                "modalities": {},
                "warnings": [],
                "is_finished": False,
                "debug": False,
            }
            config = {"configurable": {"thread_id": "test_pipeline_thread"}}
            result = await pipeline_multiagent_graph.ainvoke(initial_state, config)
            self.assertTrue(result.get("is_finished"))
            self.assertIn("checklist", result)
            self.assertIn("results", result)
            print("[TEST] End-to-end execution completed! Results count:", len(result.get("results", [])))
            print("[TEST] Checklist criteria count:", len(result.get("checklist", [])))

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
