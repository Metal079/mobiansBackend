"""Decode actual normalized media to verify the GPU reference resolution cap."""
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
from video_references import normalize_reference_video
from video_core import VideoInputError


def metadata(path):
    reader = imageio_ffmpeg.read_frames(str(path))
    try:
        return next(reader)
    finally:
        reader.close()


class ReferenceVideoTests(unittest.TestCase):
    def test_twenty_second_and_generated_reference_keep_their_ending_and_audio(self):
        with TemporaryDirectory() as directory:
            source=Path(directory)/'source.mp4'
            output=Path(directory)/'normalized.mp4'
            for frames in (480,481):
                subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-v','error',
                    '-f','lavfi','-i','testsrc2=s=128x96:r=24',
                    '-f','lavfi','-i','sine=frequency=440:sample_rate=32000',
                    '-frames:v',str(frames),'-t',str(frames/24),'-c:v','libx264',
                    '-preset','ultrafast','-c:a','aac',str(source)],check=True,timeout=30)
                normalized=normalize_reference_video(source.read_bytes(),True)
                output.write_bytes(normalized.media)
                count,_=imageio_ffmpeg.count_frames_and_secs(str(output))
                self.assertEqual(count,frames)
                self.assertTrue(metadata(output).get('audio_codec'))
                self.assertGreaterEqual(normalized.duration,20)
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-v','error',
                '-f','lavfi','-i','color=s=128x96:r=24:d=20.125',
                '-c:v','libx264',str(source)],check=True,timeout=30)
            with self.assertRaises(VideoInputError):
                normalize_reference_video(source.read_bytes(),False)

    def test_high_resolution_inputs_fit_04_mp_and_keep_aspect_ratio(self):
        # Include a below-cap source whose dimensions ComfyUI would round above
        # the cap, and a wide clip that also needs the existing long-side limit.
        for width, height in [(832, 1248), (1920, 1080), (1440, 1440),
                              (3840, 2160), (728, 562), (2560, 256)]:
            with self.subTest(size=(width, height)), TemporaryDirectory() as directory:
                source = Path(directory) / "source.mp4"
                output = Path(directory) / "normalized.mp4"
                subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-y", "-v", "error",
                                "-f", "lavfi", "-i", f"testsrc2=s={width}x{height}:r=30:d=0.5",
                                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                                str(source)], check=True, timeout=30)
                normalized = normalize_reference_video(source.read_bytes(), False)
                output.write_bytes(normalized.media)
                info = metadata(output)
                actual_w, actual_h = info["size"]
                self.assertLessEqual(actual_w * actual_h, 409600)
                self.assertLessEqual(max(actual_w, actual_h), 1280)
                self.assertLessEqual(actual_w, width)
                self.assertLessEqual(actual_h, height)
                self.assertLessEqual(abs(actual_w - actual_h * width / height),
                                     2 * max(1, width / height))
                self.assertEqual(info["fps"], 24)
                # Installed MiniMax's reference canvas rounds to a 32-pixel grid.
                self.assertLessEqual(max(32, round(actual_w / 32) * 32)
                                     * max(32, round(actual_h / 32) * 32), 409600)
                self.assertAlmostEqual(info["duration"], 0.5, delta=0.05)
                if (width, height) == (832, 1248):
                    self.assertEqual(info["size"], (512, 768))
                if width == height:
                    self.assertEqual(info["size"], (640, 640))

    def test_small_video_stays_small_and_audio_remains_optional(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source.mp4"
            output = Path(directory) / "normalized.mp4"
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-y", "-v", "error",
                            "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=0.5",
                            "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                            str(source)], check=True, timeout=30)
            for use_audio in (True, False):
                with self.subTest(use_audio=use_audio):
                    normalized = normalize_reference_video(source.read_bytes(), use_audio)
                    output.write_bytes(normalized.media)
                    info = metadata(output)
                    self.assertEqual(info["size"], (320, 180))
                    self.assertEqual(info["fps"], 24)
                    self.assertEqual(bool(info.get("audio_codec")), use_audio)
                    self.assertEqual(normalized.has_audio, use_audio)


if __name__ == "__main__":
    unittest.main()
