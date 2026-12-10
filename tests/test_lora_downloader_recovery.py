import asyncio
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import psycopg
from aiohttp import web
from aiohttp.test_utils import TestServer

import lora_downloader_service as downloader
from test_lora_downloader_civitai_fallback import CASES, FakePool, version_payload
from test_lora_downloader_download import FakeResponse, FakeSession


class LoraDownloaderRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        downloader.is_downloading = False

    def test_pool_checks_connections_before_checkout(self):
        with patch.object(downloader.psycopg_pool, 'AsyncConnectionPool') as factory:
            downloader.create_database_pool()
        self.assertIs(factory.call_args.kwargs['check'], factory.check_connection)
        self.assertFalse(factory.call_args.kwargs['open'])

    async def test_status_write_retries_a_connection_lost_after_checkout(self):
        cursor = AsyncMock()
        cursor.execute.side_effect = [psycopg.OperationalError('idle-session timeout'), None]
        connection = MagicMock()
        connection.cursor.return_value.__aenter__ = AsyncMock(return_value=cursor)
        pool = MagicMock()
        pool.connection.return_value.__aenter__ = AsyncMock(return_value=connection)

        with (
            patch.object(downloader, 'db_pool', pool),
            patch.object(downloader.asyncio, 'sleep', AsyncMock()),
        ):
            await downloader.update_suggestion_status(123, 'downloaded')

        self.assertEqual(cursor.execute.await_count, 2)
        self.assertEqual(pool.connection.call_count, 2)
        self.assertEqual(cursor.execute.await_args.args[1]['status'], 'downloaded')

    async def test_failed_status_write_propagates_after_retries(self):
        pool = MagicMock()
        pool.connection.return_value.__aenter__ = AsyncMock(
            side_effect=psycopg.OperationalError('database unavailable')
        )
        with (
            patch.object(downloader, 'db_pool', pool),
            patch.object(downloader.asyncio, 'sleep', AsyncMock()),
        ):
            with self.assertRaisesRegex(psycopg.OperationalError, 'database unavailable'):
                await downloader.update_suggestion_status(123, 'failed')
        self.assertEqual(pool.connection.call_count, downloader.MAX_RETRIES)

    async def test_metadata_write_retries_without_another_download(self):
        write = AsyncMock(side_effect=[psycopg.OperationalError('connection lost'), 42])
        with (
            patch.object(downloader, '_upload_metadata', write),
            patch.object(downloader.asyncio, 'sleep', AsyncMock()),
        ):
            self.assertEqual(await downloader.upload_metadata({'version_id': 123}), 42)
        self.assertEqual(write.await_count, 2)

    async def test_recovery_requeues_only_unfinished_downloads(self):
        cursor = AsyncMock()
        cursor.fetchall.return_value = [(123,), (456,)]
        connection = MagicMock()
        connection.cursor.return_value.__aenter__ = AsyncMock(return_value=cursor)
        pool = MagicMock()
        pool.connection.return_value.__aenter__ = AsyncMock(return_value=connection)

        with patch.object(downloader, 'db_pool', pool):
            await downloader.recover_interrupted_downloads()
        sql = cursor.execute.await_args.args[0]
        self.assertIn("WHERE status = 'downloading'", sql)
        self.assertIn("SET status = 'approved'", sql)

    async def test_recovery_reuses_complete_file_but_redownloads_partial_file(self):
        content = b'complete model contents'
        expected_hash = hashlib.sha256(content).hexdigest()
        case = CASES[1]
        version = version_payload(case)
        version['files'][0]['hashes']['SHA256'] = expected_hash
        suggestion = (case['version_id'], 'requestor', case['name'], case['version'])

        for existing_content, needs_download in [(content, False), (b'partial', True)]:
            with self.subTest(needs_download=needs_download), tempfile.TemporaryDirectory() as temp_dir:
                name = downloader.sanitize_filename(case['name'])
                version_name = downloader.sanitize_filename(case['version'])
                file_path = Path(temp_dir) / 'Illustrious' / name / f'{name}-{version_name}-{case["version_id"]}.safetensors'
                file_path.parent.mkdir(parents=True)
                file_path.write_bytes(existing_content)
                statuses = AsyncMock()
                download = AsyncMock(return_value=True)
                upload = AsyncMock(return_value=42)
                with (
                    patch.object(downloader, 'LORAS_FOLDER', temp_dir),
                    patch.object(downloader, 'db_pool', FakePool([suggestion])),
                    patch.object(downloader, 'recover_interrupted_downloads', AsyncMock()),
                    patch.object(downloader, 'fetch_lora_version', AsyncMock(return_value=version)),
                    patch.object(downloader, 'fetch_lora_model', AsyncMock(return_value={'name': case['name']})),
                    patch.object(downloader, 'update_suggestion_status', statuses),
                    patch.object(downloader, 'download_file_async', download),
                    patch.object(downloader, 'upload_metadata', upload),
                    patch.object(downloader, 'notify_lora_downloaded', AsyncMock()),
                ):
                    await downloader.process_approved_loras()
                self.assertEqual(download.await_count, int(needs_download))
                upload.assert_awaited_once()
                statuses.assert_any_await(case['version_id'], 'downloaded')

    async def test_hash_failure_preserves_existing_file_and_removes_staging_file(self):
        session = FakeSession([FakeResponse(200, chunks=[b'corrupt replacement'])])
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / 'model.safetensors'
            file_path.write_bytes(b'original verified file')
            with (
                patch.object(downloader, 'http_session', session),
                patch.object(downloader, 'MAX_RETRIES', 1),
            ):
                with self.assertRaisesRegex(RuntimeError, 'Hash mismatch'):
                    await downloader.download_file_async('https://example.test/model', str(file_path), '0' * 64)
            self.assertEqual(file_path.read_bytes(), b'original verified file')
            self.assertFalse(Path(str(file_path) + '.part').exists())

    async def test_actual_stalled_http_stream_times_out_and_cleans_partial_file(self):
        release = asyncio.Event()

        async def stalled_download(request):
            response = web.StreamResponse()
            await response.prepare(request)
            await response.write(b'partial')
            await release.wait()
            return response

        app = web.Application()
        app.router.add_get('/model', stalled_download)
        # Disable the socket timeout: the application progress guard must catch
        # the stall on its own, independently of transport timeout callbacks.
        timeout = aiohttp.ClientTimeout(total=2, connect=1, sock_read=None)
        async with TestServer(app) as server, aiohttp.ClientSession() as session:
            with tempfile.TemporaryDirectory() as temp_dir:
                file_path = Path(temp_dir) / 'model.safetensors'
                try:
                    with (
                        patch.object(downloader, 'http_session', session),
                        patch.object(downloader, 'CIVITAI_API_KEY', None),
                        patch.object(downloader.aiohttp, 'ClientTimeout', return_value=timeout),
                        patch.object(downloader, 'DOWNLOAD_NO_PROGRESS_SECONDS', 0.05),
                        patch.object(downloader, 'MAX_RETRIES', 1),
                    ):
                        with self.assertRaisesRegex(RuntimeError, r'No file data received.*after 7 bytes'):
                            await downloader.download_file_async(str(server.make_url('/model')), str(file_path))
                finally:
                    release.set()
                self.assertFalse(file_path.exists())
                self.assertFalse(Path(str(file_path) + '.part').exists())


if __name__ == '__main__':
    unittest.main()
