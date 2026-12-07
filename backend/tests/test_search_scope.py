import unittest
from types import SimpleNamespace

from pydantic import ValidationError
from backend.schemas.search import UnifiedSearchRequest
from backend.services.search_scope import filter_search_scope


class SearchScopeTests(unittest.TestCase):
    def frame(self, video, number):
        return {"video_id": video, "frame_name": f"{video}_0001_{number:06d}.webp", "frame_id": 999999}

    def test_ranges_use_source_frame_and_per_video_fps_inclusive(self):
        scope = UnifiedSearchRequest(time_ranges=[{"start": 0, "end": 16}, {"start": 32, "end": 35}])
        frames = [self.frame('A_V001', n) for n in [0, 400, 401, 800, 875, 876]]
        frames += [self.frame('B_V001', 480), self.frame('B_V001', 481)]
        result = filter_search_scope(frames, scope, {'A_V001': 25, 'B_V001': 30})
        self.assertEqual([x['time_seconds'] for x in result], [0, 16, 32, 35, 16])

    def test_exclusion_and_lock_intersection(self):
        scope = UnifiedSearchRequest(video_ids=['A_V001', 'B_V001'], excluded_video_ids=['B_V001'])
        frames = [self.frame(v, 0) for v in ['A_V001', 'B_V001', 'C_V001']]
        self.assertEqual(filter_search_scope(frames, scope, {}), frames[:1])

    def test_nested_frames_and_best_shot_are_pruned(self):
        a, b = self.frame('A_V001', 0), self.frame('B_V001', 0)
        scope = UnifiedSearchRequest(excluded_video_ids=['B_V001'])
        results = [{'clusters': [{'shots': [b, a], 'best_shot': b}]}]
        filtered = filter_search_scope(results, scope, {})
        self.assertEqual(filtered[0]['clusters'][0]['shots'], [a])
        self.assertEqual(filtered[0]['clusters'][0]['best_shot'], a)
        self.assertEqual(results[0]['clusters'][0]['shots'], [b, a])
        self.assertEqual(filter_search_scope([{'shots': [b]}], scope, {}), [])

    def test_unknown_fps_does_not_leak_frames(self):
        scope = UnifiedSearchRequest(time_ranges=[{'start': 0, 'end': 16}])
        self.assertEqual(filter_search_scope([self.frame('A_V001', 0)], scope, {}), [])

    def test_invalid_ranges(self):
        for start, end in [(-1, 2), (3, 2), (0, float('inf')), (float('nan'), 2)]:
            with self.assertRaises(ValidationError):
                UnifiedSearchRequest(time_ranges=[{'start': start, 'end': end}])

    def test_empty_scope_preserves_frames(self):
        frames = [self.frame('A_V001', 1234)]
        self.assertEqual(filter_search_scope(frames, UnifiedSearchRequest(), {}), frames)

    def test_dropped_frames_are_removed_before_result_groups_are_returned(self):
        from unittest.mock import patch
        from backend.services.dropped_frames import filter_dropped_frames

        kept = self.frame('A_V001', 25)
        dropped = self.frame('A_V001', 50)
        grouped = [{'shots': [kept, dropped], 'best_shot': dropped}]
        with patch('backend.services.dropped_frames.dropped_frame_names', return_value=frozenset({dropped['frame_name']})):
            filtered = filter_dropped_frames(grouped)

        self.assertEqual(filtered[0]['shots'], [kept])
        self.assertEqual(filtered[0]['best_shot'], kept)


class SearchScopeEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def test_vector_queries_receive_the_blacklist_before_top_k(self):
        from unittest.mock import patch
        from backend.services import search

        if search.q_models is None:
            self.skipTest('qdrant-client is not installed in this test environment')

        captured = {}

        class FakeQdrant:
            def query_points(self, **kwargs):
                captured.update(kwargs)
                return SimpleNamespace(points=[])

        with patch.object(search.runtime, 'qdrant_client', FakeQdrant()), patch.object(search, 'pending_dropped_frame_names', return_value=frozenset({'A_V001_0001_000025.webp'})):
            await search._search_qdrant([0.1], 'beit3', limit=10)

        must_not = captured['query_filter'].must_not
        self.assertEqual(must_not[0].key, 'frame_name')
        self.assertIn('A_V001_0001_000025.webp', must_not[0].match.any)

    async def test_milvus_queries_receive_the_blacklist_before_top_k(self):
        from unittest.mock import patch
        from backend.services import search

        captured = {}

        class FakeMilvus:
            def search(self, **kwargs):
                captured.update(kwargs)
                return [[]]

        with patch.object(search.runtime, 'milvus_client', FakeMilvus()), patch.object(search, 'pending_dropped_frame_names', return_value=frozenset({'A_V001_0001_000025.webp'})):
            await search._search_milvus([0.1], 'beit3', limit=10)

        self.assertIn("other_payload['frame_name'] not in", captured['filter'])
        self.assertIn('A_V001_0001_000025.webp', captured['filter'])

    async def test_milvus_query_omits_blacklist_after_index_removal(self):
        from unittest.mock import patch
        from backend.services import search

        captured = {}

        class FakeMilvus:
            def search(self, **kwargs):
                captured.update(kwargs)
                return [[]]

        with patch.object(search.runtime, 'milvus_client', FakeMilvus()), patch.object(
            search, 'pending_dropped_frame_names', return_value=frozenset()
        ):
            await search._search_milvus([0.1], 'beit3', limit=10)

        self.assertNotIn('filter', captured)

    async def test_drop_similar_frames_persists_only_matches_above_threshold(self):
        from fastapi import BackgroundTasks
        from unittest.mock import AsyncMock, patch
        from backend.api import search as api
        from backend.schemas.search import ConfirmDropSimilarFramesRequest

        request = ConfirmDropSimilarFramesRequest(
            source_frame_name='A_V001_0001_000000.webp',
            frame_names=['A_V001_0001_000000.webp', 'B_V001_0001_000025.webp'],
            threshold=0.97,
            dropped_by='tester',
        )
        matches = [
            {'frame_name': 'A_V001_0001_000000.webp', 'score': 1.0},
            {'frame_name': 'B_V001_0001_000025.webp', 'score': 0.971},
            {'frame_name': 'C_V001_0001_000025.webp', 'score': 0.97},
        ]
        tasks = BackgroundTasks()
        with patch.object(api, 'get_stored_vector', AsyncMock(return_value=[0.1, 0.2])), patch.object(api, 'search_qdrant', AsyncMock(return_value=matches)) as search, patch.object(api, 'record_dropped_frames', return_value=2) as record, patch.object(api, 'VECTOR_DATABASE', 'milvus'), patch.object(api.runtime, 'milvus_client', object()), patch.object(api.runtime, 'meili_client', object()), patch.object(api, 'remove_from_milvus') as remove, patch.object(api, 'remove_from_meili'), patch.object(api, 'mark_frames_removed'):
            response = await api.drop_similar_frames(request, tasks)
            self.assertEqual(len(tasks.tasks), 1)
            self.assertFalse(remove.called)
            tasks.tasks[0].func(*tasks.tasks[0].args, **tasks.tasks[0].kwargs)

        self.assertEqual(
            [item['frame_name'] for item in response['dropped_frames']],
            ['A_V001_0001_000000.webp', 'B_V001_0001_000025.webp'],
        )
        self.assertEqual(search.call_args.kwargs['limit'], api.DROP_SIMILAR_MAX_FRAMES + 1)
        self.assertEqual(record.call_args.kwargs['dropped_by'], 'tester')
        self.assertEqual(remove.call_args.args[1], set(request.frame_names))
        self.assertTrue(response['cleanup_pending'])

    async def test_drop_preview_is_read_only_and_confirmation_rejects_changed_group(self):
        from fastapi import BackgroundTasks, HTTPException
        from unittest.mock import AsyncMock, patch
        from backend.api import search as api
        from backend.schemas.search import ConfirmDropSimilarFramesRequest, DropSimilarFramesRequest

        source = 'A_V001_0001_000000.webp'
        match = 'B_V001_0001_000025.webp'
        with (
            patch.object(api, 'find_drop_candidates', AsyncMock(return_value=[
                {'frame_name': source, 'score': 1.0}, {'frame_name': match, 'score': 0.971},
            ])),
            patch.object(api, 'record_dropped_frames') as record,
        ):
            preview = await api.preview_drop_similar_frames(DropSimilarFramesRequest(source_frame_name=source))
            self.assertEqual(preview['count'], 2)
            record.assert_not_called()

            with self.assertRaises(HTTPException) as error:
                await api.drop_similar_frames(ConfirmDropSimilarFramesRequest(
                    source_frame_name=source, frame_names=[source],
                ), BackgroundTasks())
            self.assertEqual(error.exception.status_code, 409)
            record.assert_not_called()

    async def test_drop_similar_frames_reembeds_selected_keyframe_when_lookup_fails(self):
        from fastapi import BackgroundTasks
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import AsyncMock, patch
        from backend.api import search as api
        from backend.schemas.search import ConfirmDropSimilarFramesRequest

        request = ConfirmDropSimilarFramesRequest(
            source_frame_name='A_V001_0001_000000.webp',
            frame_names=['A_V001_0001_000000.webp'],
        )
        with TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / request.source_frame_name
            image_path.write_bytes(b'not-a-real-image')
            with (
                patch.object(api, 'get_stored_vector', AsyncMock(return_value=None)),
                patch.object(api, 'resolve_keyframe_path', AsyncMock(return_value=image_path)),
                patch.object(api, 'embed_image_bytes', AsyncMock(return_value=[0.1, 0.2])) as embed,
                patch.object(api, 'search_qdrant', AsyncMock(return_value=[])) as search,
                patch.object(api, 'record_dropped_frames', return_value=1),
                patch.object(api, 'VECTOR_DATABASE', 'milvus'),
                patch.object(api.runtime, 'milvus_client', object()),
                patch.object(api.runtime, 'meili_client', object()),
                patch.object(api, 'remove_from_milvus'),
                patch.object(api, 'remove_from_meili'),
                patch.object(api, 'mark_frames_removed'),
            ):
                response = await api.drop_similar_frames(request, BackgroundTasks())

        self.assertEqual(response['dropped_count'], 1)
        self.assertEqual(embed.call_args.args[:2], ('beit3', b'not-a-real-image'))
        self.assertEqual(embed.call_args.kwargs['filename'], request.source_frame_name)
        self.assertEqual(search.call_args.args[0], [0.1, 0.2])

    async def test_single_search_filters_before_pagination(self):
        from unittest.mock import AsyncMock, patch
        from backend.api import search as api
        frames = [
            {'video_id': video, 'frame_name': f'{video}_0001_000025.webp', 'shot_id': '1', 'score': 1}
            for video in ['A_V001', 'B_V001']
        ]
        request = UnifiedSearchRequest(ocr_query='test', excluded_video_ids=['A_V001'], page_size=1)
        with patch.object(api, 'search_ocr_asr_on_meilisearch_async', AsyncMock(return_value=frames)):
            response = await api.search_unified(request.model_dump_json(), None)
        self.assertEqual(response['total_results'], 1)
        self.assertEqual(response['results'][0]['best_shot']['video_id'], 'B_V001')

    async def test_similar_frames_honor_time_and_exclusion(self):
        from unittest.mock import AsyncMock, patch
        from backend.api import search as api
        frames = [
            {'video_id': video, 'frame_name': f'{video}_0001_{frame:06d}.webp'}
            for video, frame in [('A_V001', 25), ('B_V001', 25), ('B_V001', 500)]
        ]
        request = UnifiedSearchRequest(excluded_video_ids=['A_V001'], time_ranges=[{'start': 0, 'end': 16}])
        with patch.object(api, 'find_similar_frames', AsyncMock(return_value=frames)), patch.object(api, 'load_fps_mapping', return_value={'A_V001': 25, 'B_V001': 25}):
            response = await api.similar_frames('A_V001_0001_000000.webp', search_scope=request.model_dump_json())
        self.assertEqual(len(response['results']), 1)
        self.assertEqual(response['results'][0]['frame_name'], 'B_V001_0001_000025.webp')

    async def test_semantic_asr_filters_before_pagination(self):
        from unittest.mock import AsyncMock, patch
        from backend.api import search as api
        from backend.schemas.search import SemanticAsrSearchRequest
        results = [{'shots': [{'video_id': v, 'frame_name': f'{v}_0001_000025.webp'}]} for v in ['A_V001', 'B_V001']]
        request = SemanticAsrSearchRequest(query_text='test', excluded_video_ids=['A_V001'], page_size=1)
        with patch.object(api, 'search_semantic_asr', AsyncMock(return_value=(results, 2))):
            response = await api.search_semantic_asr_endpoint(request)
        self.assertEqual(response['total_results'], 1)
        self.assertEqual(response['results'][0]['shots'][0]['video_id'], 'B_V001')

    async def test_time_scope_reaches_vector_retrieval_before_top_k(self):
        from unittest.mock import AsyncMock, patch
        from backend.api import search as api
        inside = 'A_V001_0001_000025.webp'
        outside = 'A_V001_0001_005000.webp'
        request = UnifiedSearchRequest(query_text='cat', time_ranges=[{'start': 0, 'end': 16}])
        retrieval = AsyncMock(return_value={})
        with patch.object(api.runtime, 'video_frame_mapping', {'A_V001': [inside, outside]}), patch.object(api, 'load_fps_mapping', return_value={'A_V001': 25}), patch.object(api, 'search_all_models', retrieval):
            await api.search_unified(request.model_dump_json(), None)
        self.assertEqual(retrieval.call_args.kwargs['candidate_frame_names'], [inside])


    async def test_semantic_asr_max_videos_limit(self):
        from unittest.mock import AsyncMock, patch
        from backend.api import search as api
        from backend.schemas.search import SemanticAsrSearchRequest
        results = [
            {'video_id': 'A_V001', 'shots': [{'video_id': 'A_V001', 'frame_name': 'A_V001_0001_000025.webp'}]},
            {'video_id': 'A_V001', 'shots': [{'video_id': 'A_V001', 'frame_name': 'A_V001_0001_000050.webp'}]},
            {'video_id': 'B_V001', 'shots': [{'video_id': 'B_V001', 'frame_name': 'B_V001_0001_000025.webp'}]},
            {'video_id': 'C_V001', 'shots': [{'video_id': 'C_V001', 'frame_name': 'C_V001_0001_000025.webp'}]},
        ]
        request = SemanticAsrSearchRequest(query_text='test', max_videos=2, page_size=10)
        with patch.object(api, 'search_semantic_asr', AsyncMock(return_value=(results, 4))):
            response = await api.search_semantic_asr_endpoint(request)
        # Should only return scenes from the first 2 distinct videos (A_V001 and B_V001)
        returned_vids = list(dict.fromkeys([item['video_id'] for item in response['results']]))
        self.assertEqual(returned_vids, ['A_V001', 'B_V001'])
        self.assertEqual(response['total_results'], 3)


if __name__ == '__main__':
    unittest.main()
