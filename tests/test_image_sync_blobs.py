import base64
import unittest
from unittest.mock import patch

from fastapi import HTTPException

import backend


class FakeCursor:
    def __init__(self, rows):
        self.rows = rows
        self.query = None
        self.params = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute(self, query, params=None):
        self.query = query
        self.params = params

    async def fetchall(self):
        return self.rows

    async def fetchone(self):
        return (len(self.rows), sum(len(row[1]) for row in self.rows))


class FakeConnection:
    def __init__(self, cursor):
        self.cursor_instance = cursor

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def cursor(self):
        return self.cursor_instance


class FakePool:
    def __init__(self, cursor):
        self.cursor = cursor

    def connection(self):
        return FakeConnection(self.cursor)


class ImageSyncBlobTests(unittest.IsolatedAsyncioTestCase):
    async def test_get_synced_image_blobs_dedupes_ids_and_encodes_blobs(self):
        cursor = FakeCursor([
            ("img-1", b"one"),
            ("img-2", b"two"),
        ])
        request = backend.SyncImageBlobsRequest(
            image_uuids=["img-1", "img-1", " ", "img-2"]
        )

        with patch.object(backend, "db_pool", FakePool(cursor)):
            response = await backend.get_synced_image_blobs(request, {"user_id": "user-1"})

        self.assertEqual(cursor.params, ("user-1", ["img-1", "img-2"]))
        self.assertEqual(response, [
            {"image_uuid": "img-1", "image_blob": base64.b64encode(b"one").decode("utf-8")},
            {"image_uuid": "img-2", "image_blob": base64.b64encode(b"two").decode("utf-8")},
        ])

    async def test_get_synced_image_blobs_rejects_oversized_batches(self):
        request = backend.SyncImageBlobsRequest(
            image_uuids=[f"img-{i}" for i in range(backend.MAX_SYNC_BLOB_BATCH_SIZE + 1)]
        )

        with self.assertRaises(HTTPException) as raised:
            await backend.get_synced_image_blobs(request, {"user_id": "user-1"})

        self.assertEqual(raised.exception.status_code, 400)
