import asyncio
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import imageio_ffmpeg
from PIL import Image, ImageChops

import video_watermark
import video_worker
from video_core import VIDEO_ASPECTS, video_watermark_layer
from video_extension_core import run_ffmpeg


def create_video(path, size, sound=False):
    args = ["-f", "lavfi", "-i", f"color=c=blue:s={size[0]}x{size[1]}:r=24:d=1"]
    if sound:
        args += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=32000:duration=1"]
    run_ffmpeg(args + ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                       "-c:a", "aac", "-frames:v", "24", path])


def read_video(path):
    reader = imageio_ffmpeg.read_frames(str(path))
    try:
        metadata = next(reader)
        frames = [Image.frombytes("RGB", metadata["size"], frame) for frame in reader]
        return metadata, frames
    finally:
        reader.close()


class ReferenceVideoWatermarkTests(unittest.IsolatedAsyncioTestCase):
    def worker(self):
        worker = video_worker.VideoWorker.__new__(video_worker.VideoWorker)
        worker.update_progress = AsyncMock()
        return worker

    async def test_every_frame_has_watermark_in_all_aspects_and_preserves_audio(self):
        for aspect, settings in VIDEO_ASPECTS.items():
            with self.subTest(aspect=aspect), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "generated.mp4"
                size = (settings["width"], settings["height"])
                await asyncio.to_thread(create_video, source, size, True)
                before, original = await asyncio.to_thread(read_video, source)
                original_audio = await asyncio.to_thread(run_ffmpeg,
                    ["-i", source, "-vn", "-c:a", "copy", "-f", "adts", "pipe:1"], capture=True)
                worker = self.worker()
                output = dict(filename=source.name, subfolder="", type="output")
                job = dict(id="reference-job", generation_mode="ref2v", output_format="video")
                with patch.object(video_worker, "COMFY_OUTPUT_ROOT", root):
                    result = await worker.prepare_output(job, output)
                    destination = root / result["filename"]
                    digest = hashlib.sha256(destination.read_bytes()).digest()
                    # Recovery uses the same Comfy history after the raw file is gone.
                    with patch.object(video_worker, "watermark_generated_video", side_effect=AssertionError("Already stamped")):
                        self.assertEqual(await worker.prepare_output(job, output), result)
                    self.assertEqual(hashlib.sha256(destination.read_bytes()).digest(), digest)
                metadata, frames = await asyncio.to_thread(read_video, destination)
                self.assertEqual(metadata["size"], size)
                self.assertEqual(metadata["fps"], before["fps"])
                self.assertEqual(len(frames), 24)
                audio = await asyncio.to_thread(run_ffmpeg,
                    ["-i", destination, "-vn", "-c:a", "copy", "-f", "adts", "pipe:1"], capture=True)
                self.assertEqual(audio, original_audio)
                # Sample solid interiors of the white lettering on every frame.
                layer = video_watermark_layer(size)
                points = [(x, y) for y in range(size[1] // 8) for x in range(size[0] // 2)
                          if layer.getpixel((x, y)) == (255, 255, 255, 128)]
                self.assertGreater(len(points), 20)
                for frame in frames:
                    self.assertGreater(sum(frame.getpixel(p)[0] for p in points) / len(points), 90)
                    self.assertLess(frame.getpixel((size[0] - 10, size[1] - 10))[0], 10)
                self.assertIsNotNone(ImageChops.difference(original[0], frames[0]).getbbox())
                self.assertFalse(source.exists())
                self.assertFalse(list(root.glob("*.part.mp4")))

    async def test_silent_video_and_gif_keep_watermark_and_recover(self):
        for output_format in ("video", "gif"):
            with self.subTest(output_format=output_format), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "generated.mp4"
                await asyncio.to_thread(create_video, source, (512, 768))
                job = dict(id="reference-job", generation_mode="ref2v", output_format=output_format)
                output = dict(filename=source.name, subfolder="", type="output")
                worker = self.worker()
                with patch.object(video_worker, "COMFY_OUTPUT_ROOT", root):
                    result = await worker.prepare_output(job, output)
                    destination = root / result["filename"]
                    digest = destination.read_bytes()
                    self.assertEqual(await worker.prepare_output(job, output), result)
                    self.assertEqual(destination.read_bytes(), digest)
                if output_format == "video":
                    metadata, frames = await asyncio.to_thread(read_video, destination)
                    self.assertFalse(metadata.get("audio_codec"))
                else:
                    with Image.open(destination) as gif:
                        self.assertEqual(gif.size, (512, 768))
                        self.assertEqual(gif.info["loop"], 0)
                        duration = 0
                        frames = []
                        for index in range(gif.n_frames):
                            gif.seek(index)
                            duration += gif.info["duration"]
                            frames.append(gif.convert("RGB"))
                        self.assertAlmostEqual(duration / 1000, 1, delta=.03)
                    self.assertFalse(list(root.glob("*.mp4")))
                for frame in frames:
                    self.assertGreater(frame.crop((10, 8, 140, 45)).getchannel("R").getextrema()[1], 90)

    async def test_failed_watermark_keeps_raw_video_and_removes_partial_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "generated.mp4"
            await asyncio.to_thread(create_video, source, (128, 96))
            original = source.read_bytes()

            def fail(arguments):
                Path(arguments[-1]).write_bytes(b"partial")
                raise RuntimeError("Encoder failed")

            with patch.object(video_worker, "COMFY_OUTPUT_ROOT", root), patch.object(video_watermark, "run_ffmpeg", side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, "Encoder failed"):
                    await self.worker().prepare_output(
                        dict(id="reference-job", generation_mode="ref2v"),
                        dict(filename=source.name, subfolder="", type="output"))
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(list(root.iterdir()), [source])


if __name__ == "__main__":
    unittest.main()
