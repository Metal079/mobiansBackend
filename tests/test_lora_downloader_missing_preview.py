"""A CivitAI version without a usable preview image still downloads.

CivitAI's public API returns no images for some models (seen on minor-flagged
ones in November 2026) although its website shows them. Those LoRAs are saved
with no image and a "Needs a preview image" note that the admin panel shows.
"""
import unittest
from unittest.mock import AsyncMock, call, patch

import lora_downloader_service as downloader
from test_lora_downloader_civitai_fallback import CASES, FakePool, version_payload


class LoraDownloaderMissingPreviewTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        downloader.is_downloading = False

    async def run_cycle(self, images):
        case = CASES[0]
        version = version_payload(case)
        version["images"] = images
        statuses = AsyncMock()
        upload = AsyncMock(return_value=123)
        download = AsyncMock(return_value=True)
        notify = AsyncMock()
        suggestion = (case["version_id"], "requestor", case["name"], case["version"])

        with (
            patch.object(downloader, "db_pool", FakePool([suggestion])),
            patch.object(downloader, "fetch_lora_version", AsyncMock(return_value=version)),
            patch.object(
                downloader,
                "fetch_lora_model",
                AsyncMock(return_value={"name": case["name"], "nsfw": False, "minor": True}),
            ),
            patch.object(downloader, "update_suggestion_status", statuses),
            patch.object(downloader, "download_file_async", download),
            patch.object(downloader, "upload_metadata", upload),
            patch.object(downloader, "notify_lora_downloaded", notify),
            patch.object(downloader, "file_matches_hash", return_value=False),
        ):
            await downloader.process_approved_loras()

        return case, statuses, upload, download, notify

    async def test_no_images_downloads_with_null_image_and_note(self):
        case, statuses, upload, download, notify = await self.run_cycle([])

        download.assert_awaited_once()
        upload.assert_awaited_once()
        self.assertIsNone(upload.await_args.args[0]["image_url"])
        self.assertIn(
            call(case["version_id"], "downloaded", "Needs a preview image: CivitAI provided none for this version"),
            statuses.await_args_list,
        )
        self.assertNotIn("failed", [c.args[1] for c in statuses.await_args_list])
        notify.assert_awaited_once()

    async def test_video_only_previews_download_with_their_own_note(self):
        case, statuses, upload, _, _ = await self.run_cycle(
            [{"url": "https://image.civitai.com/clip.mp4", "type": "video"}]
        )

        self.assertIsNone(upload.await_args.args[0]["image_url"])
        self.assertIn(
            call(case["version_id"], "downloaded", "Needs a preview image: CivitAI only provided video/GIF previews"),
            statuses.await_args_list,
        )

    async def test_static_preview_is_kept_and_no_note_recorded(self):
        case, statuses, upload, _, _ = await self.run_cycle(
            [{"url": "https://image.civitai.com/gwen.jpeg", "type": "image"}]
        )

        self.assertEqual(upload.await_args.args[0]["image_url"], "https://image.civitai.com/gwen.jpeg")
        self.assertIn(call(case["version_id"], "downloaded"), statuses.await_args_list)

    def test_note_prefix_matches_the_backend_cleanup(self):
        import backend

        self.assertEqual(downloader.MISSING_PREVIEW_NOTE_PREFIX, backend.LORA_MISSING_PREVIEW_NOTE_PREFIX)
        self.assertTrue(downloader.missing_preview_note([]).startswith(downloader.MISSING_PREVIEW_NOTE_PREFIX))


if __name__ == "__main__":
    unittest.main()
