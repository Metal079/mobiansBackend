"""Guide H3 with a selected soundtrack and retain its original audio in the result."""
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg

from video_core import VideoInputError, h3_audio_steps
from video_extension_core import run_ffmpeg


def prepare_audio_guidance(video: bytes, audio: bytes, folder: Path, frames: int) -> tuple[Path, Path]:
    """Align the selected video and PCM waveform before joint H3 sampling.

    Pad the waveform before VAE encoding: padding the encoded latent instead
    would leave an unlocked tail in the native AV concatenation node.
    """
    samples = h3_audio_steps(frames) * 800
    if not video or not audio:
        raise VideoInputError("The original audio guidance inputs are missing.")
    folder.mkdir(parents=True, exist_ok=True)
    target_video, target_audio = folder / 'reference.mp4', folder / 'audio.wav'
    with TemporaryDirectory(prefix='prepare-', dir=folder) as directory:
        scratch = Path(directory)
        source_video, source_audio = scratch / 'source.mp4', scratch / 'source.m4a'
        source_video.write_bytes(video)
        source_audio.write_bytes(audio)
        source_frames, _ = imageio_ffmpeg.count_frames_and_secs(str(source_video))
        reference_frames = min(frames, source_frames + (5 - source_frames % 17) % 17)
        run_ffmpeg(['-protocol_whitelist', 'file,pipe', '-i', source_video,
            '-vf', 'fps=24,tpad=stop_mode=clone:stop_duration=1',
            '-frames:v', reference_frames, '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18',
            '-movflags', '+faststart', scratch / 'reference.mp4'], timeout=90)
        run_ffmpeg(['-protocol_whitelist', 'file,pipe', '-i', source_audio, '-vn',
            '-af', f'aresample=32000,apad,atrim=end_sample={samples}',
            '-ar', '32000', '-ac', '2', '-c:a', 'pcm_s16le', scratch / 'audio.wav'], timeout=90)
        (scratch / 'reference.mp4').replace(target_video)
        (scratch / 'audio.wav').replace(target_audio)
    return target_video, target_audio


def verify_guided_output(path: Path, expected_frames: int) -> int:
    frames, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
    if frames != expected_frames:
        raise RuntimeError(f"Audio-guided output has {frames} frames; expected {expected_frames}.")
    return frames


def extract_original_audio(data: bytes) -> bytes:
    """Copy MP4-compatible source audio; convert other codecs to AAC once."""
    with TemporaryDirectory(prefix='mobians-original-audio-') as directory:
        source=Path(directory)/'source.video'
        target=Path(directory)/'soundtrack.m4a'
        source.write_bytes(data)
        reader=imageio_ffmpeg.read_frames(str(source),output_params=['-frames:v','1'])
        try:
            codec=next(reader).get('audio_codec')
            next(reader)
        finally:
            reader.close()
        if not codec:
            raise VideoInputError('The selected video has no audio track.')
        args=['-protocol_whitelist','file,pipe','-i',source,'-map','0:a:0','-vn']
        try:
            encoding=['-c:a','copy'] if codec=='aac' else ['-c:a','aac','-b:a','192k']
            run_ffmpeg([*args,*encoding,'-movflags','+faststart',target],timeout=90)
        except VideoInputError:
            run_ffmpeg([*args,'-c:a','aac','-b:a','192k','-movflags','+faststart',target],timeout=90)
        if not target.is_file() or not target.stat().st_size:
            raise VideoInputError('The selected video has no usable audio track.')
        return target.read_bytes()


def replace_generated_audio(source: Path, destination: Path, audio: bytes) -> None:
    """Keep encoded video intact. Trim long audio; short audio ends in silence."""
    reader=imageio_ffmpeg.read_frames(str(source),output_params=['-frames:v','1'])
    try:
        metadata=next(reader)
        next(reader)
    finally:
        reader.close()
    frames,_=imageio_ffmpeg.count_frames_and_secs(str(source))
    seconds=frames/metadata['fps']
    temporary=destination.with_name(f'{destination.stem}.part.mp4')
    try:
        with TemporaryDirectory(prefix='mobians-original-audio-') as directory:
            soundtrack=Path(directory)/'soundtrack.m4a'
            soundtrack.write_bytes(audio)
            # The input duration limit applies only to audio, leaving all video
            # packets intact. AAC trimming follows its packet boundaries.
            run_ffmpeg(['-i',source,'-t',str(seconds),'-i',soundtrack,
                '-map','0:v:0','-map','1:a:0','-c','copy','-movflags','+faststart',temporary],timeout=120)
            if not temporary.is_file() or not temporary.stat().st_size:
                raise RuntimeError('Keeping original audio did not produce an output.')
            temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
