"""Burn the Mobians watermark into generated video, independent of model output."""

from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg

from video_core import video_watermark_layer
from video_extension_core import run_ffmpeg


def watermark_generated_video(source: Path, destination: Path) -> None:
    reader = imageio_ffmpeg.read_frames(str(source), output_params=["-frames:v", "1"])
    try:
        metadata = next(reader)
        next(reader)
    finally:
        reader.close()

    # Publish only a complete encode. A retry can reuse the final file without
    # stamping it twice; failed encodes leave the original available for recovery.
    temporary = destination.with_name(f"{destination.stem}.part.mp4")
    try:
        with TemporaryDirectory(prefix="mobians-watermark-") as directory:
            overlay = Path(directory) / "watermark.png"
            video_watermark_layer(metadata["size"]).save(overlay)
            run_ffmpeg([
                "-i", source, "-i", overlay,
                "-filter_complex", "[0:v:0][1:v:0]overlay=0:0:eof_action=repeat[marked]",
                "-map", "[marked]", "-map", "0:a:0?",
                "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart",
                temporary,
            ])
            if not temporary.is_file() or not temporary.stat().st_size:
                raise RuntimeError("Video watermarking did not produce an output")
            temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
