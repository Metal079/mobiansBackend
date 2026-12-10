import subprocess
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import uuid4
from PIL import Image
from video_extension_core import run_ffmpeg

import video_worker


class VideoHeartbeatTests(unittest.IsolatedAsyncioTestCase):
    async def test_storage_refresh_preserves_offline_reason(self):
        worker = video_worker.VideoWorker.__new__(video_worker.VideoWorker)
        worker.stop_event = asyncio.Event()
        worker.current_job_id = None
        worker.worker_status = "offline"
        worker.worker_message = "ComfyUI system_stats returned HTTP 500"
        worker._storage_status = lambda: (True, "1500 GB available")
        worker._publish_heartbeat = AsyncMock(side_effect=lambda: worker.stop_event.set())
        await worker.heartbeat_loop()
        worker._publish_heartbeat.assert_awaited_once_with()
        self.assertEqual(worker.worker_message, "ComfyUI system_stats returned HTTP 500")


class VideoOutputSelectionTests(unittest.TestCase):
    def test_generated_video_wins_over_extension_and_reference_input_previews(self):
        for filename, subfolder in (
            ("guide.mov", "video_extensions/job-id"),
            ("job-id_ref_video_0.mp4", "mobians_video"),
        ):
            with self.subTest(input_filename=filename):
                generated = dict(filename="raw_00001_.mp4", subfolder="video/MiniMax_H3", type="output")
                history = {"outputs": {
                    "200": {"images": [dict(filename=filename, subfolder=subfolder, type="input")], "animated": [True]},
                    "92": {"images": [generated], "animated": [True]},
                }}
                self.assertEqual(video_worker._video_output(history), generated)

    def test_input_preview_without_saved_video_is_not_a_completed_generation(self):
        history = {"outputs": {
            "200": {"images": [dict(filename="guide.mov", type="input")]},
        }}
        self.assertIsNone(video_worker._video_output(history))

    def test_only_the_save_video_node_can_supply_the_result(self):
        history = {
            "prompt": {"filename": "unrelated.mp4", "type": "output"},
            "outputs": {"200": {"images": [dict(filename="preview.mp4", type="output")]}},
        }
        self.assertIsNone(video_worker._video_output(history))

    def test_save_video_rejects_input_temporary_and_untyped_files(self):
        for storage_type in ("input", "temp", None):
            with self.subTest(storage_type=storage_type):
                item = dict(filename="preview.mp4")
                if storage_type is not None:
                    item["type"] = storage_type
                self.assertIsNone(video_worker._video_output({"outputs": {"92": {"images": [item]}}}))

    def test_supported_saved_video_formats_and_missing_subfolder(self):
        for extension in ("mp4", "webm", "mov", "mkv", "MP4"):
            with self.subTest(extension=extension):
                item = dict(filename=f"generated.{extension}", type="output")
                self.assertEqual(
                    video_worker._video_output({"outputs": {"92": {"images": [item]}}}),
                    {**item, "subfolder": ""},
                )

    def test_empty_or_non_video_results_are_not_completed_videos(self):
        for history in (None, [], {}, {"outputs": None}, {"outputs": []},
                        {"outputs": {"92": {"images": [dict(filename="thumbnail.png", type="output")]}}}):
            with self.subTest(history=history):
                self.assertIsNone(video_worker._video_output(history))


class VideoWorkerGifConversionTests(unittest.IsolatedAsyncioTestCase):
    async def test_extension_gif_contains_original_and_addition_and_recovers_without_rejoining(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);inputs=root/'input';outputs=root/'output';inputs.mkdir();outputs.mkdir()
            job_id=str(uuid4());folder=outputs/'video/MiniMax_H3/extensions'/job_id;folder.mkdir(parents=True)
            source=inputs/'source.mp4';raw=folder/'raw_00001.mp4'
            run_ffmpeg(['-f','lavfi','-i','color=c=red:s=128x96:r=24:d=2',
                '-f','lavfi','-i','sine=frequency=440:sample_rate=32000:duration=2',
                '-c:v','libx264','-preset','ultrafast','-c:a','aac','-frames:v',48,source])
            run_ffmpeg(['-f','lavfi','-i','color=c=blue:s=128x96:r=24:d=6.583333',
                '-c:v','libx264','-preset','ultrafast','-an','-frames:v',158,raw])
            worker=video_worker.VideoWorker.__new__(video_worker.VideoWorker)
            worker.update_progress=AsyncMock();worker.http=object()
            metadata=dict(source_input_name='source.mp4',source_width=128,source_height=96,
                source_frame_count=48,source_has_audio=True,added_frame_count=119,context_frame_count=39)
            worker.extension_inputs=AsyncMock(return_value=metadata)
            job=dict(id=job_id,generation_mode='extend',output_format='gif',disable_sound=True)
            original=dict(filename=raw.name,subfolder=folder.relative_to(outputs).as_posix(),type='output')
            with patch.object(video_worker,'COMFY_INPUT_ROOT',inputs),patch.object(video_worker,'COMFY_OUTPUT_ROOT',outputs):
                result=await worker.prepare_output(job,original)
                self.assertEqual(result['filename'],'complete.gif');self.assertFalse(result['has_audio'])
                self.assertLessEqual(abs(result['frame_count']-167),2)
                with Image.open(folder/'complete.gif') as gif:
                    self.assertEqual(gif.info['loop'],0)
                    self.assertGreater(gif.convert('RGB').getpixel((64,48))[0],230)
                    gif.seek(gif.n_frames-1)
                    self.assertGreater(gif.convert('RGB').getpixel((64,48))[2],230)
                self.assertFalse((folder/'complete.mp4').exists())
                metadata['source_input_name']=None
                worker.convert_gif_output=AsyncMock(side_effect=AssertionError('Must reuse the completed GIF'))
                _,saved=await worker.recover_extension_submission(job)
                self.assertEqual(saved['filename'],'complete.gif')
                self.assertEqual(await worker.prepare_output(job,saved),result)
                worker.convert_gif_output.assert_not_awaited()

    async def test_gif_conversion_runs_ffmpeg_in_thread_and_replaces_video(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory)
            source_path = output_root / "generated.mp4"
            source_path.write_bytes(b"video")

            def run_ffmpeg(command, **kwargs):
                Path(command[-1]).write_bytes(b"GIF89a")
                return subprocess.CompletedProcess(command, 0, stderr=b"")

            worker = video_worker.VideoWorker.__new__(video_worker.VideoWorker)
            worker.update_progress = AsyncMock()
            with (
                patch.object(video_worker, "COMFY_OUTPUT_ROOT", output_root),
                patch.object(video_worker, "_gif_conversion_status", return_value=("ffmpeg", "ready")),
                patch.object(video_worker.subprocess, "run", side_effect=run_ffmpeg) as run_mock,
            ):
                result = await worker.prepare_output(
                    {"id": "job-id", "output_format": "gif"},
                    {"filename": source_path.name, "subfolder": "", "type": "output"},
                )

            self.assertEqual(result["filename"], "generated.gif")
            self.assertTrue((output_root / "generated.gif").is_file())
            self.assertFalse(source_path.exists())
            worker.update_progress.assert_awaited_once_with("job-id", 97)
            self.assertEqual(run_mock.call_args.kwargs["stdout"], subprocess.DEVNULL)
            self.assertEqual(run_mock.call_args.kwargs["stderr"], subprocess.PIPE)
            self.assertFalse(run_mock.call_args.kwargs["check"])

    async def test_failed_gif_conversion_removes_partial_file_and_keeps_video(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory)
            source_path = output_root / "generated.mp4"
            source_path.write_bytes(b"video")

            def fail_ffmpeg(command, **kwargs):
                Path(command[-1]).write_bytes(b"partial")
                return subprocess.CompletedProcess(command, 1, stderr=b"conversion error")

            worker = video_worker.VideoWorker.__new__(video_worker.VideoWorker)
            worker.update_progress = AsyncMock()
            with (
                patch.object(video_worker, "COMFY_OUTPUT_ROOT", output_root),
                patch.object(video_worker, "_gif_conversion_status", return_value=("ffmpeg", "ready")),
                patch.object(video_worker.subprocess, "run", side_effect=fail_ffmpeg),
            ):
                with self.assertRaisesRegex(RuntimeError, "conversion error"):
                    await worker.prepare_output(
                        {"id": "job-id", "output_format": "gif"},
                        {"filename": source_path.name, "subfolder": "", "type": "output"},
                    )

            self.assertTrue(source_path.is_file())
            self.assertFalse((output_root / "generated.part.gif").exists())


if __name__ == "__main__":
    unittest.main()
