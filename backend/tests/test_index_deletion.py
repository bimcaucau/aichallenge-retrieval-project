import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.services import index_deletion


class _Iterator:
    def __init__(self, rows):
        self.rows = rows

    def next(self):
        rows, self.rows = self.rows, []
        return rows

    def close(self):
        pass


class _Milvus:
    def __init__(self):
        self.deleted = []
        self.filters = []

    def has_collection(self, name):
        return True

    def load_collection(self, name):
        pass

    def query_iterator(self, **kwargs):
        self.filters.append(kwargs['filter'])
        return _Iterator([
            {'id': 'correct', 'file_path': '/frames/A_V001_0001_000025.webp', 'other_payload': {}},
            {'id': 'wrong', 'file_path': '/frames/ABV001_0001_000025.webp', 'other_payload': {}},
        ])

    def delete(self, **kwargs):
        self.deleted.append(kwargs)

    def get(self, **kwargs):
        return []


class IndexDeletionTests(unittest.TestCase):
    def test_preview_and_delete_use_exact_filename_and_collection_ids(self):
        client = _Milvus()
        name = 'A_V001_0001_000025.webp'
        with patch.object(index_deletion, 'FRAME_COLLECTIONS', ('beit3',)):
            preview = index_deletion.remove_from_milvus(client, {name})
            self.assertEqual(preview['beit3']['ids'], ['correct'])
            self.assertEqual(client.deleted, [])
            index_deletion.remove_from_milvus(client, {name}, execute=True)
        self.assertEqual(client.deleted, [{'collection_name': 'beit3', 'ids': ['correct']}])
        self.assertIn('other_payload["frame_name"]', client.filters[0])

    def test_qdrant_waits_for_acknowledged_delete_to_become_visible(self):
        class FakeQdrant:
            def __init__(self):
                self.reads = 0
                self.deleted = False

            def get_collections(self):
                return SimpleNamespace(collections=[SimpleNamespace(name='beit3')])

            def retrieve(self, **kwargs):
                self.reads += 1
                return [SimpleNamespace(id=kwargs['ids'][0])] if self.reads < 3 else []

            def delete(self, **kwargs):
                self.deleted = True
                self.assert_wait_false = kwargs['wait'] is False
                return SimpleNamespace(status='acknowledged')

        client = FakeQdrant()
        with patch.object(index_deletion, 'FRAME_COLLECTIONS', ('beit3',)), patch.object(
            index_deletion.time, 'sleep'
        ):
            report = index_deletion.remove_from_qdrant(
                client, {'A_V001_0001_000025.webp'}, execute=True,
            )
        self.assertTrue(client.deleted)
        self.assertTrue(client.assert_wait_false)
        self.assertEqual(report['beit3']['matched_points'], 1)
