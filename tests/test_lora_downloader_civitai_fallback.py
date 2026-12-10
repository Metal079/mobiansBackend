import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import lora_downloader_service as downloader


CASES = (
    {
        "model_id": 2719239,
        "version_id": 3055690,
        "name": "Gwen Tennyson (Ben 10 ~ Classic Series)",
        "version": "IL",
        "nsfw_level": 2,
    },
    {
        "model_id": 1052666,
        "version_id": 1181189,
        "name": "Gwen Tennyson [ Ben 10 : Classic ] by Leaf",
        "version": "v1.0 : illustrious",
        "nsfw_level": 1,
    },
)


def version_payload(case):
    return {
        "id": case["version_id"],
        "modelId": case["model_id"],
        "name": case["version"],
        "status": "Published",
        "nsfwLevel": case["nsfw_level"],
        "baseModel": "Illustrious",
        "trainedWords": ["gwen tennyson"],
        "model": {
            "name": case["name"],
            "type": "LORA",
            "nsfw": False,
            "poi": False,
        },
        "files": [
            {
                "name": "gwen.safetensors",
                "pickleScanResult": "Success",
                "downloadUrl": f'https://civitai.com/api/download/models/{case["version_id"]}',
                "hashes": {"SHA256": "abc123"},
            }
        ],
        "images": [{"url": "https://image.civitai.com/gwen.jpeg", "type": "image"}],
    }


class FakeResponse:
    def __init__(self, status, payload=None):
        self.status = status
        self.payload = payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    async def json(self):
        return self.payload


class FakeCursor:
    def __init__(self, suggestions):
        self.suggestions = suggestions

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    async def execute(self, *args, **kwargs):
        return None

    async def fetchall(self):
        return self.suggestions


class FakeConnection:
    def __init__(self, suggestions):
        self.suggestions = suggestions

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    def cursor(self):
        return FakeCursor(self.suggestions)


class FakePool:
    def __init__(self, suggestions):
        self.suggestions = suggestions

    def connection(self):
        return FakeConnection(self.suggestions)


class LoraDownloaderCivitaiFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        downloader.is_downloading = False

    async def test_both_known_models_recover_from_version_metadata_after_404(self):
        for case in CASES:
            with self.subTest(model_id=case["model_id"]):
                session = MagicMock()
                session.get.return_value = FakeResponse(404)
                version = version_payload(case)

                with patch.object(downloader, "http_session", session):
                    model = await downloader.fetch_lora_model(str(case["model_id"]), version)

                self.assertEqual(model["id"], case["model_id"])
                self.assertEqual(model["name"], case["name"])
                self.assertTrue(model["minor"])
                self.assertFalse(model["nsfw"])

    async def test_normal_model_response_remains_unchanged(self):
        expected = {"id": 42, "name": "Normal LoRA", "modelVersions": []}
        session = MagicMock()
        session.get.return_value = FakeResponse(200, expected)

        with patch.object(downloader, "http_session", session):
            model = await downloader.fetch_lora_model("42", None)

        self.assertIs(model, expected)

    def test_fallback_rejects_mismatched_or_unsafe_version_metadata(self):
        version = version_payload(CASES[0])
        version["modelId"] = 999
        self.assertIsNone(downloader.build_lora_model_fallback("2719239", version))

        version = version_payload(CASES[0])
        version["nsfwLevel"] = 4
        version["model"]["nsfw"] = True
        self.assertIsNone(downloader.build_lora_model_fallback("2719239", version))

    async def test_download_cycle_uses_fallback_and_reaches_download_and_metadata(self):
        case = CASES[1]
        version = version_payload(case)
        session = MagicMock()
        session.get.return_value = FakeResponse(404)
        statuses = AsyncMock()
        upload = AsyncMock(return_value=123)
        download = AsyncMock(return_value=True)

        suggestion = (case["version_id"], "requestor", case["name"], case["version"])
        with (
            patch.object(downloader, "db_pool", FakePool([suggestion])),
            patch.object(downloader, "http_session", session),
            patch.object(downloader, "fetch_lora_version", AsyncMock(return_value=version)),
            patch.object(downloader, "update_suggestion_status", statuses),
            patch.object(downloader, "download_file_async", download),
            patch.object(downloader, "upload_metadata", upload),
            patch.object(downloader, "notify_lora_downloaded", AsyncMock()),
            patch.object(downloader.os.path, "exists", return_value=False),
        ):
            await downloader.process_approved_loras()

        download.assert_awaited_once()
        upload.assert_awaited_once()
        metadata = upload.await_args.args[0]
        self.assertEqual(metadata["name"], case["name"])
        self.assertEqual(metadata["version_id"], case["version_id"])
        self.assertTrue(metadata["is_minor"])
        self.assertFalse(metadata["is_nsfw"])
        self.assertIn(
            unittest.mock.call(case["version_id"], "downloaded"),
            statuses.await_args_list,
        )

    async def test_download_failure_records_stage_and_upstream_reason(self):
        case = CASES[0]
        version = version_payload(case)
        statuses = AsyncMock()
        suggestion = (case["version_id"], "requestor", case["name"], case["version"])
        upstream_error = "CivitAI download returned HTTP 403: creator requires authentication"

        with (
            patch.object(downloader, "db_pool", FakePool([suggestion])),
            patch.object(downloader, "fetch_lora_version", AsyncMock(return_value=version)),
            patch.object(
                downloader,
                "fetch_lora_model",
                AsyncMock(return_value={"name": case["name"], "nsfw": False}),
            ),
            patch.object(downloader, "update_suggestion_status", statuses),
            patch.object(
                downloader,
                "download_file_async",
                AsyncMock(side_effect=RuntimeError(upstream_error)),
            ),
            patch.object(downloader.os.path, "exists", return_value=False),
            patch.object(downloader.asyncio, "sleep", AsyncMock()),
        ):
            await downloader.process_approved_loras()

        statuses.assert_any_await(
            case["version_id"],
            "failed",
            f"File download failed: {upstream_error}",
        )


if __name__ == "__main__":
    unittest.main()
