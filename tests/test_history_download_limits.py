"""Real ASGI routing with synthetic rows; no production data or connections."""
from datetime import datetime
import unittest
from unittest.mock import patch

import httpx
import backend


class HistoryDatabase:
    def __init__(self, count=1, size=3):
        self.count, self.size = count, size
        self.query = ''
        self.queries = []

    def connection(self): return self
    def cursor(self): return self
    async def __aenter__(self): return self
    async def __aexit__(self, *args): return False
    async def execute(self, query, params=None):
        self.query = query
        self.queries.append((query, params))
    async def fetchone(self): return (self.count, self.size)
    async def fetchall(self):
        if 'SELECT image_uuid, image_blob' in self.query:
            return [('fixture', b'abc')]
        row = ['fixture', 'prompt', None, None, 'negative', 'model', 1, 4, 48, 48, '1:1', True, 100, [], None, []]
        if 'tags, image_blob, created_at' in self.query: row += [b'abc']
        return [tuple(row + [datetime(2026, 10, 20), None, None, None])]


class HistoryDownloadLimitsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        backend.app.dependency_overrides[backend.require_auth] = lambda: {'user_id': 'test-owner'}
        self.addCleanup(backend.app.dependency_overrides.pop, backend.require_auth, None)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=backend.app), base_url='http://history.test')
        self.addAsyncCleanup(self.client.aclose)

    async def get(self, database, params=None):
        with patch.object(backend, 'db_pool', database):
            return await self.client.get('/history/sync/images', params=params,
                headers={'X-Request-ID': 'bounded-history-test'})

    async def test_legacy_149mb_download_rejected_before_blob_fetch_and_correlatable(self):
        database = HistoryDatabase(1000, 149066413)
        response = await self.get(database, {'include_blobs': 'true'})
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()['detail']['code'], 'history_bulk_download_too_large')
        self.assertIn('Reload', response.json()['detail']['message'])
        self.assertEqual(response.headers['x-request-id'], 'bounded-history-test')
        self.assertIn('X-Request-ID', response.headers['access-control-expose-headers'])
        self.assertEqual(len(database.queries), 2)
        self.assertIn('FOR SHARE', database.queries[0][0])
        self.assertIn('octet_length(image_blob)', database.queries[1][0])
        self.assertTrue(all(params[0] == 'test-owner' for _, params in database.queries))

    async def test_omitted_legacy_flag_is_also_bounded(self):
        response = await self.get(HistoryDatabase(65, 10))
        self.assertEqual(response.status_code, 413)

    async def test_small_legacy_library_preserves_compatibility(self):
        response = await self.get(HistoryDatabase(), {'include_blobs': 'true'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()[0]['image_blob'], 'YWJj')

    async def test_complete_metadata_is_not_truncated_by_blob_limit(self):
        database = HistoryDatabase(1500, 500000000)
        response = await self.get(database, {'include_blobs': 'false'})
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()[0]['image_blob'])
        self.assertEqual(len(database.queries), 1)
        self.assertNotIn('image_blob', database.queries[0][0])
        self.assertNotIn('LIMIT', database.queries[0][0])

    async def test_batch_byte_limit_rejects_before_blob_fetch_and_single_limit_is_bounded(self):
        for ids, size, code in [(['a','b'], backend.MAX_HISTORY_BLOB_BYTES + 1, 'history_blob_batch_too_large'),
                                (['a'], backend.MAX_HISTORY_SINGLE_BLOB_BYTES + 1, 'history_image_too_large')]:
            database = HistoryDatabase(len(ids), size)
            with patch.object(backend, 'db_pool', database):
                response = await self.client.post('/history/sync/images/blobs', json={'image_uuids': ids})
            self.assertEqual(response.status_code, 413)
            self.assertEqual(response.json()['detail']['code'], code)
            self.assertEqual(len(database.queries), 2)

    async def test_single_large_image_and_boundary_batch_succeed_without_full_library_read(self):
        for ids, size in [(['a'], backend.MAX_HISTORY_SINGLE_BLOB_BYTES), (['a','b'], backend.MAX_HISTORY_BLOB_BYTES)]:
            database = HistoryDatabase(len(ids), size)
            with patch.object(backend, 'db_pool', database):
                response = await self.client.post('/history/sync/images/blobs', json={'image_uuids': ids})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()[0]['image_blob'], 'YWJj')
            self.assertEqual(database.queries[-1][1], ('test-owner', ids))

    async def test_invalid_request_id_cannot_inject_arbitrary_values_into_logs(self):
        response = await self.client.options('/history/sync/images', headers={'X-Request-ID': 'private/url?token=secret'})
        self.assertRegex(response.headers['x-request-id'], r'^[a-f0-9]{12}$')
