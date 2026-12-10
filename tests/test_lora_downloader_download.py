import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import lora_downloader_service as downloader


class FakeContent:
    def __init__(self, chunks):
        self.chunks = chunks

    async def iter_chunked(self, _chunk_size):
        for chunk in self.chunks:
            yield chunk


class FakeResponse:
    def __init__(self, status, *, chunks=(), body=""):
        self.status = status
        self.content = FakeContent(chunks)
        self.body = body

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    async def text(self, **_kwargs):
        return self.body


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses.pop(0)


class LoraDownloaderDownloadTests(unittest.IsolatedAsyncioTestCase):
    async def test_preserves_file_id_query_and_uses_bearer_authentication(self):
        content = b"valid safetensors test content"
        expected_hash = hashlib.sha256(content).hexdigest()
        session = FakeSession([FakeResponse(200, chunks=[content])])
        download_url = "https://civitai.com/api/download/models/2173207?fileId=2066390"

        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "model.safetensors"
            with (
                patch.object(downloader, "http_session", session),
                patch.object(downloader, "CIVITAI_API_KEY", "test-api-key"),
            ):
                result = await downloader.download_file_async(
                    download_url,
                    str(file_path),
                    expected_hash,
                )

            self.assertTrue(result)
            self.assertEqual(file_path.read_bytes(), content)
            self.assertFalse(Path(str(file_path) + '.part').exists())

        requested_url, request_options = session.calls[0]
        self.assertEqual(requested_url, download_url)
        self.assertEqual(
            request_options["headers"]["Authorization"],
            "Bearer test-api-key",
        )
        self.assertNotIn("token", requested_url)
        self.assertEqual(request_options["timeout"].total, downloader.DOWNLOAD_ATTEMPT_SECONDS)
        self.assertEqual(request_options["timeout"].sock_read, downloader.DOWNLOAD_NO_PROGRESS_SECONDS)
        self.assertEqual(request_options["headers"]["Accept-Encoding"], 'identity')

    async def test_http_failure_includes_response_and_removes_partial_file(self):
        session = FakeSession(
            [FakeResponse(400, body='{"error":"invalid fileId"}')]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "model.safetensors"
            partial_path = Path(str(file_path) + '.part')
            partial_path.write_bytes(b"old partial download")

            with patch.object(downloader, "http_session", session):
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"HTTP 400.*invalid fileId",
                ):
                    await downloader.download_file_async(
                        "https://civitai.com/api/download/models/1?fileId=2",
                        str(file_path),
                    )

            self.assertFalse(file_path.exists())
            self.assertFalse(partial_path.exists())

    async def test_download_exceptions_are_retried(self):
        operation = AsyncMock(
            side_effect=[RuntimeError("temporary error"), True]
        )

        with patch.object(downloader.asyncio, "sleep", AsyncMock()) as sleep:
            result = await downloader.retry_with_backoff(
                operation,
                max_retries=2,
            )

        self.assertTrue(result)
        self.assertEqual(operation.await_count, 2)
        sleep.assert_awaited_once_with(downloader.RETRY_BASE_DELAY)


if __name__ == "__main__":
    unittest.main()
