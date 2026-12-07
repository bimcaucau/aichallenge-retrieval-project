import asyncio
import json
import unittest
from unittest.mock import MagicMock, patch

from backend.core import runtime
from backend.api.chatbot import pipeline_multiagent_graph


class TestMockAgentPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Preload metadata mappings
        runtime.load_scene_frame_mapping_json()
        runtime.load_scene_frame_mapping_sentence_level_json()
        runtime.load_frame_context_json()

    def test_full_pipeline_mock_execution(self):
        """
        Runs an end-to-end mock test of the 4-node Agent Pipeline:
        Search Prompt -> [Checklist Node] -> CheckList
        Search Prompt -> [Search Node] -> Candidates -> Canvas
        Canvas + CheckList -> [Select Node] -> Selected Candidates -> Artifacts (sentence & semantic ASR)
        Selected Candidates + Artifacts + CheckList -> [Verify Node] -> Results
        """
        async def _run():
            prompt = "Chương trình thời sự 60 giây tin tức thời tiết triều cường"

            # 1. Prepare Mock Candidates from Search Node
            mock_candidates = [
                {
                    "frame_name": "L21_V001_0004_000338.webp",
                    "video_id": "L21_V001",
                    "frame_id": 338,
                    "fps": 25.0,
                    "score": 0.92,
                    "modality": "text",
                },
                {
                    "frame_name": "L21_V001_0004_000500.webp",
                    "video_id": "L21_V001",
                    "frame_id": 500,
                    "fps": 25.0,
                    "score": 0.88,
                    "modality": "ocr",
                },
                {
                    "frame_name": "L21_V001_0004_000600.webp",
                    "video_id": "L21_V001",
                    "frame_id": 600,
                    "fps": 25.0,
                    "score": 0.81,
                    "modality": "asr",
                },
            ]

            # 2. Setup Mock LLM / VLM responses
            mock_llm = MagicMock()

            def mock_llm_invoke(messages):
                # Analyze prompt to determine which node is calling
                content = str(messages)
                resp = MagicMock()

                if "Checklist Generation Specialist" in content or "atomic verification checklist" in content:
                    # Checklist Node response
                    resp.content = json.dumps({
                        "checklist": [
                            {
                                "id": "c1",
                                "category": "entity",
                                "description": "Người dẫn chương trình bản tin thời sự hoặc trường quay tin tức",
                                "is_mandatory": True,
                                "weight": 1.0,
                            },
                            {
                                "id": "c2",
                                "category": "ocr",
                                "description": "Chữ hoặc logo '60 Giây' hoặc đài truyền hình",
                                "is_mandatory": False,
                                "weight": 0.8,
                            },
                            {
                                "id": "c3",
                                "category": "visual",
                                "description": "Hình ảnh ngập lụt, triều cường hoặc thời tiết",
                                "is_mandatory": True,
                                "weight": 1.0,
                            },
                            {
                                "id": "c4",
                                "category": "asr",
                                "description": "Phát thanh viên đọc bản tin hoặc nhắc đến thời tiết, triều cường",
                                "is_mandatory": False,
                                "weight": 0.7,
                            },
                        ]
                    })
                    return resp

                elif "Multi-Modal Visual Critic" in content or "inspecting a" in content:
                    # Select Node (Canvas Inspection) response
                    resp.content = json.dumps({
                        "selected_frames": [
                            {
                                "number": 1,
                                "relevance": 95.0,
                                "reason": "Trường quay thời sự 60 giây rõ nét với người dẫn chương trình",
                            },
                            {
                                "number": 2,
                                "relevance": 88.0,
                                "reason": "Cảnh quay hiện trường bản tin thời sự",
                            },
                        ]
                    })
                    return resp

                elif "Multi-Modal Verification Specialist" in content or "CHECKLIST CRITERIA" in content:
                    # Verify Node (Fact Checking) response
                    resp.content = json.dumps({
                        "verification_results": [
                            {
                                "checklist_id": "c1",
                                "satisfied": True,
                                "confidence": 0.98,
                                "evidence": "MC ngồi tại trường quay thời sự thời điểm bắt đầu bản tin",
                            },
                            {
                                "checklist_id": "c2",
                                "satisfied": True,
                                "confidence": 0.92,
                                "evidence": "Xuất hiện logo và tiêu đề 60 Giây",
                            },
                            {
                                "checklist_id": "c3",
                                "satisfied": True,
                                "confidence": 0.85,
                                "evidence": "Hình ảnh đồ họa dự báo thời tiết và triều cường",
                            },
                            {
                                "checklist_id": "c4",
                                "satisfied": True,
                                "confidence": 0.90,
                                "evidence": "Lời thoại ASR đề cập đến đài truyền hình và tin thời sự",
                            },
                        ],
                        "total_score": 93.5,
                        "is_passed": True,
                        "summary_reason": "Thỏa mãn đầy đủ các tiêu chí bắt buộc c1, c3 và tiêu chí phụ c2, c4.",
                    })
                    return resp

                # Default fallback
                resp.content = json.dumps({"status": "ok"})
                return resp

            mock_llm.invoke = MagicMock(side_effect=mock_llm_invoke)
            mock_llm.ainvoke = MagicMock(side_effect=mock_llm_invoke)

            # 3. Patch search_candidates and runtime.llm_multiagent
            with patch("backend.api.chatbot.search_candidates", return_value=mock_candidates), \
                 patch("backend.core.runtime.llm_multiagent", mock_llm), \
                 patch("backend.api.chatbot.model", mock_llm):

                initial_state = {
                    "original_query": prompt,
                    "search_prompt": prompt,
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
                config = {"configurable": {"thread_id": "mock_test_pipeline_thread"}}

                print("\n" + "=" * 80)
                print(">>> STARTING MOCK AGENT PIPELINE RUN <<<")
                print(f"Query: '{prompt}'")
                print("=" * 80)

                final_state = await pipeline_multiagent_graph.ainvoke(initial_state, config)

                # 4. Assertions & Output Inspection
                self.assertTrue(final_state.get("is_finished"))

                # Node 1: Checklist
                checklist = final_state.get("checklist", [])
                self.assertEqual(len(checklist), 4)
                print(f"\n[1. CHECKLIST NODE] Generated {len(checklist)} criteria:")
                for c in checklist:
                    req = "MANDATORY" if c.get("is_mandatory") else "OPTIONAL"
                    print(f"   * [{c['id']}] ({c['category']}) [{req}] {c['description']} (w={c.get('weight')})")

                # Node 2: Search Candidates & Canvases
                candidates = final_state.get("candidates", [])
                canvases = final_state.get("canvases", [])
                self.assertEqual(len(candidates), 3)
                print(f"\n[2. SEARCH NODE] Retrieved {len(candidates)} candidates across modalities:")
                for cand in candidates:
                    print(f"   * Frame: {cand['frame_name']} | Modality: {cand.get('modality')} | Score: {cand.get('score')}")
                print(f"   * Generated {len(canvases)} visual canvas(es)")

                # Node 3: Selected Candidates & Artifacts
                selected = final_state.get("selected_candidates", [])
                artifacts = final_state.get("artifacts", {})
                self.assertTrue(len(selected) > 0)
                print(f"\n[3. SELECT NODE] VLM selected {len(selected)} candidate(s):")
                for sel in selected:
                    print(f"   * Frame: {sel['frame_name']} | Selection Score: {sel.get('selection_score')} | Reason: {sel.get('selection_reason')}")

                # Verify Artifacts contain sentence-level and semantic-level ASR
                self.assertTrue(len(artifacts) > 0)
                print(f"\n[4. EXTRACT ARTIFACTS] Extracted artifacts for {len(artifacts)} candidate(s):")
                for f_name, art in artifacts.items():
                    print(f"   * Frame: {f_name} (Video: {art.get('video_id')}, Time: {art.get('timestamp_sec')}s)")
                    sent_asr = art.get("asr_sentence_level")
                    sem_asr = art.get("asr_semantic_level")
                    if sent_asr:
                        print(f"     - Verbatim Sentence ASR: [{sent_asr.get('sentence_id')}] \"{sent_asr.get('text')[:75]}...\"")
                    if sem_asr:
                        print(f"     - Semantic Scene ASR:    [{sem_asr.get('scene_id')}] \"{sem_asr.get('summary')[:75]}...\"")
                    self.assertIsNotNone(sent_asr, "Candidate artifact must contain asr_sentence_level")
                    self.assertIsNotNone(sem_asr, "Candidate artifact must contain asr_semantic_level")

                # Node 4: Verify Node (Final Results)
                results = final_state.get("results", [])
                self.assertTrue(len(results) > 0)
                print(f"\n[5. VERIFY NODE] Final Verified Results ({len(results)} items):")
                for r in results:
                    status = "PASSED" if r.get("is_passed") else "FAILED"
                    print(f"   * [{status}] Frame: {r.get('frame_name')} | Final Score: {r.get('verification_score')}")
                    print(f"     Summary Reason: {r.get('summary_reason')}")
                    for vr in r.get("verification_results", []):
                        sat = "✓" if vr.get("satisfied") else "✗"
                        print(f"       [{sat}] {vr.get('checklist_id')}: conf={vr.get('confidence')} | {vr.get('evidence')}")

                print("\n" + "=" * 80)
                print(">>> MOCK AGENT PIPELINE TEST COMPLETED SUCCESSFULLY! <<<")
                print("=" * 80 + "\n")

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()

