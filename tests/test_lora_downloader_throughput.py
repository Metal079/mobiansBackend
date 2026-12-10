import asyncio
import hashlib
import re
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

import lora_downloader_service as downloader


class LoraDownloaderThroughputTests(unittest.IsolatedAsyncioTestCase):
    async def run_download(self, handler, *, content=b'abcdefghij', initial=b'', **settings):
        app = web.Application()
        app.router.add_get('/model', handler)
        connector = aiohttp.TCPConnector(force_close=True)
        async with TestServer(app) as server, aiohttp.ClientSession(connector=connector) as session:
            with tempfile.TemporaryDirectory() as temp_dir:
                file_path = Path(temp_dir) / 'model.safetensors'
                partial = Path(str(file_path) + '.part')
                if initial:
                    partial.write_bytes(initial)
                with (
                    patch.object(downloader, 'http_session', session),
                    patch.object(downloader, 'CIVITAI_API_KEY', None),
                    patch.object(downloader, 'RETRY_BASE_DELAY', 0),
                    patch.multiple(downloader, **settings) if settings else nullcontext(),
                ):
                    result = await downloader.download_file_async(
                        str(server.make_url('/model')), str(file_path),
                        hashlib.sha256(content).hexdigest(),
                    )
                self.assertTrue(result)
                self.assertEqual(file_path.read_bytes(), content)
                self.assertFalse(partial.exists())

    async def test_continuous_trickle_reconnects_and_resumes_without_losing_prefix(self):
        content = bytes(range(256)) * 1024
        attempts = []
        resumed = asyncio.Event()

        async def serve(request):
            attempts.append((request.headers.get('Range'), id(request.transport)))
            if len(attempts) == 1:
                response = web.StreamResponse(headers={'Content-Length': str(len(content))})
                await response.prepare(request)
                try:
                    for offset in range(0, len(content), 256):
                        await response.write(content[offset:offset + 256])
                        # Bytes keep arriving much faster than the idle timeout,
                        # reproducing a slow stream that the previous guard missed.
                        await asyncio.sleep(0.01)
                except (ConnectionResetError, aiohttp.ClientConnectionError):
                    pass
                return response
            offset = int(re.fullmatch(r'bytes=(\d+)-', request.headers['Range']).group(1))
            resumed.set()
            return web.Response(status=206, body=content[offset:], headers={
                'Content-Range': f'bytes {offset}-{len(content) - 1}/{len(content)}',
            })

        await self.run_download(
            serve, content=content,
            DOWNLOAD_SPEED_WINDOW_SECONDS=0.05,
            DOWNLOAD_MIN_BYTES_PER_SECOND=1024 * 1024,
            DOWNLOAD_NO_PROGRESS_SECONDS=1,
        )
        self.assertTrue(resumed.is_set())
        self.assertEqual(len(attempts), 2)
        self.assertIsNone(attempts[0][0])
        self.assertNotEqual(attempts[0][1], attempts[1][1])

    async def test_existing_partial_survives_service_restart_and_requests_suffix(self):
        ranges = []

        async def serve(request):
            ranges.append(request.headers.get('Range'))
            return web.Response(status=206, body=b'fghij', headers={'Content-Range': 'bytes 5-9/10'})

        await self.run_download(serve, initial=b'abcde')
        self.assertEqual(ranges, ['bytes=5-'])

    async def test_healthy_continuous_transfer_above_minimum_is_not_retried(self):
        content = bytes(range(256)) * 2048
        attempts = []

        async def serve(request):
            attempts.append(request.headers.get('Range'))
            response = web.StreamResponse(headers={'Content-Length': str(len(content))})
            await response.prepare(request)
            for offset in range(0, len(content), 32 * 1024):
                await response.write(content[offset:offset + 32 * 1024])
                await asyncio.sleep(0.005)
            return response

        await self.run_download(
            serve, content=content, DOWNLOAD_SPEED_WINDOW_SECONDS=0.03,
            DOWNLOAD_MIN_BYTES_PER_SECOND=128 * 1024,
        )
        self.assertEqual(attempts, [None])

    async def test_server_ignoring_range_restarts_without_appending_duplicate_bytes(self):
        ranges = []

        async def serve(request):
            ranges.append(request.headers.get('Range'))
            return web.Response(body=b'abcdefghij')

        await self.run_download(serve, initial=b'abcde')
        self.assertEqual(ranges, ['bytes=5-'])

    async def test_wrong_content_range_is_discarded_then_retried_from_zero(self):
        ranges = []

        async def serve(request):
            ranges.append(request.headers.get('Range'))
            if len(ranges) == 1:
                return web.Response(status=206, body=b'bcdefghij', headers={'Content-Range': 'bytes 1-9/10'})
            return web.Response(body=b'abcdefghij')

        await self.run_download(serve, initial=b'abcde')
        self.assertEqual(ranges, ['bytes=5-', None])

    async def test_rejected_range_is_discarded_then_retried_from_zero(self):
        ranges = []

        async def serve(request):
            ranges.append(request.headers.get('Range'))
            if len(ranges) == 1:
                return web.Response(status=416, headers={'Content-Range': 'bytes */10'})
            return web.Response(body=b'abcdefghij')

        await self.run_download(serve, initial=b'oversized saved contents')
        self.assertEqual(ranges, ['bytes=24-', None])

    async def test_corrupt_saved_prefix_fails_hash_then_retries_complete_file(self):
        ranges = []

        async def serve(request):
            ranges.append(request.headers.get('Range'))
            if len(ranges) == 1:
                return web.Response(status=206, body=b'fghij', headers={'Content-Range': 'bytes 5-9/10'})
            return web.Response(body=b'abcdefghij')

        await self.run_download(serve, initial=b'wrong')
        self.assertEqual(ranges, ['bytes=5-', None])

    async def test_already_complete_staging_file_is_verified_without_http(self):
        async def serve(request):
            self.fail('A complete verified staging file should not be downloaded again')

        await self.run_download(serve, initial=b'abcdefghij')

    async def test_payload_disconnect_preserves_prefix_for_resumed_retry(self):
        ranges = []

        async def serve(request):
            ranges.append(request.headers.get('Range'))
            if len(ranges) == 1:
                response = web.StreamResponse(headers={'Content-Length': '10'})
                await response.prepare(request)
                await response.write(b'abcde')
                await asyncio.sleep(0.02)
                request.transport.close()
                return response
            return web.Response(status=206, body=b'fghij', headers={'Content-Range': 'bytes 5-9/10'})

        await self.run_download(serve)
        self.assertEqual(ranges, [None, 'bytes=5-'])

    async def test_total_deadline_bounds_all_retries_including_backoff(self):
        attempt = AsyncMock(side_effect=aiohttp.ClientConnectionError('temporary problem'))
        with (
            patch.object(downloader, '_download_file_attempt', attempt),
            patch.object(downloader, 'DOWNLOAD_MAX_SECONDS', 0.05),
            patch.object(downloader, 'RETRY_BASE_DELAY', 0.2),
        ):
            with self.assertRaisesRegex(RuntimeError, 'limit across all attempts'):
                await downloader.download_file_async('https://example.test/model', 'unused', 'hash')
        attempt.assert_awaited_once()

    async def test_permanent_http_failure_does_not_repeat_download(self):
        attempts = []

        async def serve(request):
            attempts.append(True)
            return web.Response(status=403, text='authentication required')

        app = web.Application()
        app.router.add_get('/model', serve)
        async with TestServer(app) as server, aiohttp.ClientSession() as session:
            with (
                tempfile.TemporaryDirectory() as temp_dir,
                patch.object(downloader, 'http_session', session),
                patch.object(downloader, 'CIVITAI_API_KEY', None),
            ):
                with self.assertRaisesRegex(RuntimeError, 'HTTP 403'):
                    await downloader.download_file_async(str(server.make_url('/model')), str(Path(temp_dir) / 'model'))
        self.assertEqual(len(attempts), 1)


if __name__ == '__main__':
    unittest.main()
