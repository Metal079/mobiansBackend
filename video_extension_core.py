"""Validated media, frame planning, and native H3 continuation.

The original stays independent. Each extension renders a bounded tail-guided
window; only its new suffix is joined to a normalized copy of the original.
"""
from __future__ import annotations

import io
import math
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
from PIL import Image

from video_core import (VIDEO_MAX_FRAME_BYTES, VideoInputError, build_minimax_h3_workflow,
                        normalize_video_frame)
from video_pricing import video_price_quote

EXTENSION_PRICING_VERSION = "extend-04mp-v2"
EXTENSION_PRICES = {5: 110, 6: 140, 7: 190, 8: 220, 9: 250, 10: 270,
                    11: 300, 12: 330, 13: 330, 14: 380, 15: 420}
EXTENSION_FPS = 24
EXTENSION_CONTEXT_FRAMES = 39
# Keep already booked jobs recoverable across the context upgrade.
EXTENSION_SUPPORTED_CONTEXT_FRAMES = (22, 39)
# Reserve the ninth native image slot for the current scene from the video ending.
EXTENSION_MAX_REFERENCE_IMAGES = 8
EXTENSION_MAX_SECONDS = 60
EXTENSION_MAX_BYTES = 50 * 1024 * 1024
EXTENSION_MAX_PIXELS = 640 * 640
EXTENSION_MAX_SIDE = 1280
EXTENSION_AUDIO_RATE = 32000
EXTENSION_BLEND_MS = 20


def extension_quote(duration_seconds: int, reference_image_count: int = 0) -> dict:
    if type(duration_seconds) is not int or duration_seconds not in EXTENSION_PRICES:
        raise VideoInputError("Choose a whole number from 5 through 15 seconds to add.")
    if type(reference_image_count) is not int or not 0 <= reference_image_count <= EXTENSION_MAX_REFERENCE_IMAGES:
        raise VideoInputError("Use up to 8 reference images for an extension.")
    reference_cost = video_price_quote(duration_seconds, "ref2v", reference_image_count)["reference_cost"]
    frames = math.floor(duration_seconds * EXTENSION_FPS / 17 + .5) * 17
    return dict(pricing_version=EXTENSION_PRICING_VERSION, duration_seconds=duration_seconds,
                credit_cost=EXTENSION_PRICES[duration_seconds] + reference_cost,
                base_cost=EXTENSION_PRICES[duration_seconds], reference_cost=reference_cost,
                reference_image_count=reference_image_count, added_frame_count=frames,
                added_duration_seconds=round(frames / EXTENSION_FPS, 6),
                context_frame_count=EXTENSION_CONTEXT_FRAMES)


def extension_config(enabled: bool) -> dict:
    return dict(enabled=enabled, pricing_version=EXTENSION_PRICING_VERSION,
                prices={str(k): v for k, v in EXTENSION_PRICES.items()}, durations=list(EXTENSION_PRICES),
                added_seconds={str(k): extension_quote(k)["added_duration_seconds"] for k in EXTENSION_PRICES},
                min_source_seconds=EXTENSION_CONTEXT_FRAMES / EXTENSION_FPS,
                context_seconds=EXTENSION_CONTEXT_FRAMES / EXTENSION_FPS,
                max_reference_images=EXTENSION_MAX_REFERENCE_IMAGES, max_frame_bytes=VIDEO_MAX_FRAME_BYTES,
                max_source_seconds=EXTENSION_MAX_SECONDS, max_source_bytes=EXTENSION_MAX_BYTES,
                accepted_source_types=["video/mp4", "video/quicktime", "video/webm", "image/gif"])


def extension_dimensions(width: int, height: int) -> tuple[int, int, int, int]:
    if width < 64 or height < 64 or width * height > 8_294_400:
        raise VideoInputError("Videos must be at least 64 pixels per side and no larger than 4K.")
    scale = min(1.0, math.sqrt(EXTENSION_MAX_PIXELS / (width * height)),
                EXTENSION_MAX_SIDE / max(width, height))
    while True:
        w, h = round(width * scale / 2) * 2, round(height * scale / 2) * 2
        if min(w, h) < 64:
            raise VideoInputError("This video is too narrow or wide to extend. Use a less extreme aspect ratio.")
        cw, ch = math.ceil(w / 32) * 32, math.ceil(h / 32) * 32
        if cw * ch <= EXTENSION_MAX_PIXELS and max(cw, ch) <= EXTENSION_MAX_SIDE:
            return w, h, cw, ch
        scale *= .99


@dataclass(frozen=True)
class ExtensionMedia:
    width: int
    height: int
    frames: int
    has_audio: bool

    @property
    def seconds(self) -> float:
        return self.frames / EXTENSION_FPS

    @property
    def canvas(self) -> tuple[int, int]:
        return math.ceil(self.width / 32) * 32, math.ceil(self.height / 32) * 32

    @property
    def padding(self) -> tuple[int, int]:
        cw, ch = self.canvas
        return (cw - self.width) // 4 * 2, (ch - self.height) // 4 * 2


@dataclass(frozen=True)
class UploadedExtensionMedia:
    media: bytes
    info: ExtensionMedia
    thumbnail: bytes
    thumbnail_mime: str


def run_ffmpeg(arguments: list, *, capture: bool = False, timeout: int = 180) -> bytes:
    try:
        result = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-y", "-v", "error", "-xerror", *map(str, arguments)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
            stderr=subprocess.PIPE, timeout=timeout, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VideoInputError("Video processing timed out or was unavailable. Try a smaller MP4 video.") from exc
    if result.returncode:
        raise VideoInputError("The video could not be processed. Try exporting it as an H.264 MP4 video.")
    return result.stdout if capture else b""


def _gif_input_options(path: Path) -> list[str]:
    with path.open('rb') as source:
        is_gif = source.read(6) in (b'GIF87a', b'GIF89a')
    # A looping GIF represents one source animation, never repeated footage.
    return ["-ignore_loop", "1"] if is_gif else []


def _metadata(path: Path) -> dict:
    reader = imageio_ffmpeg.read_frames(str(path), input_params=["-protocol_whitelist", "file,pipe", *_gif_input_options(path)],
                                       output_params=["-frames:v", "1"])
    try:
        info = next(reader)
        next(reader)
        return info
    except (OSError, RuntimeError, ValueError, StopIteration) as exc:
        raise VideoInputError("The selected file does not contain a readable video.") from exc
    finally:
        reader.close()


def probe_extension_media(path: Path, *, validate_source: bool = True) -> ExtensionMedia:
    meta = _metadata(path)
    try:
        frames, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
    except (RuntimeError, ValueError) as exc:
        raise VideoInputError("The video could not be decoded completely.") from exc
    if not math.isfinite(meta["fps"]) or abs(meta["fps"] - EXTENSION_FPS) > .01:
        raise VideoInputError("The video could not be normalized to 24 fps.")
    info = ExtensionMedia(meta["size"][0], meta["size"][1], frames, bool(meta.get("audio_codec")))
    if frames <= 0:
        raise VideoInputError("The selected video is empty.")
    if validate_source:
        if not min(EXTENSION_SUPPORTED_CONTEXT_FRAMES) <= frames <= EXTENSION_MAX_SECONDS * EXTENSION_FPS:
            raise VideoInputError("Choose a video between about 1 second and 60 seconds long.")
        if tuple(extension_dimensions(info.width, info.height)[:2]) != (info.width, info.height):
            raise VideoInputError("The normalized video exceeds the supported dimensions.")
        if float(meta.get("duration") or 0) > info.seconds + .15:
            raise VideoInputError("The video has mismatched audio/video timing. Export it as a standard MP4 and try again.")
    return info


def normalize_extension_source(source: Path, destination: Path, *, allow_copy: bool = False) -> ExtensionMedia:
    gif_options = _gif_input_options(source)
    if gif_options:
        try:
            with Image.open(source) as gif:
                extension_dimensions(*gif.size)
                if not getattr(gif, 'is_animated', False):
                    raise VideoInputError("Choose an animated GIF with more than one frame.")
        except (OSError, Image.DecompressionBombError) as exc:
            raise VideoInputError("The GIF could not be read. Try another animated GIF.") from exc
    meta = _metadata(source)
    width, height = meta["size"]
    w, h, _, _ = extension_dimensions(width, height)
    duration = float(meta.get("duration") or 0)
    if not math.isfinite(duration) or duration > EXTENSION_MAX_SECONDS + .15:
        raise VideoInputError("The original video must be 60 seconds or shorter.")
    temporary = destination.with_name(destination.stem + ".part.mp4")
    try:
        if allow_copy and not gif_options and (w, h) == (width, height) and abs(meta["fps"] - EXTENSION_FPS) < .01:
            shutil.copyfile(source, temporary)
        else:
            args = ["-protocol_whitelist", "file,pipe", *gif_options, "-i", source, "-map", "0:v:0",
                    "-vf", f"fps=24,scale={w}:{h}:flags=lanczos,setsar=1,setpts=PTS-STARTPTS",
                    "-t", EXTENSION_MAX_SECONDS + 1, "-r", EXTENSION_FPS, "-fps_mode", "cfr",
                    "-video_track_timescale", "24000", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-map_metadata", "-1", "-map_chapters", "-1"]
            if meta.get("audio_codec"):
                args += ["-map", "0:a:0", "-af", "aresample=32000,asetpts=PTS-STARTPTS",
                         "-c:a", "aac", "-ar", EXTENSION_AUDIO_RATE, "-ac", "2"]
            else:
                args += ["-an"]
            run_ffmpeg(args + ["-movflags", "+faststart", temporary])
        if temporary.stat().st_size > EXTENSION_MAX_BYTES:
            raise VideoInputError("The normalized original exceeds 50 MB. Use a smaller video.")
        info = probe_extension_media(temporary)
        temporary.replace(destination)
        return info
    finally:
        temporary.unlink(missing_ok=True)


def normalize_uploaded_extension(data: bytes) -> UploadedExtensionMedia:
    if not data or len(data) > EXTENSION_MAX_BYTES:
        raise VideoInputError("Choose a nonempty video up to 50 MB.")
    if not (data[4:8] == b"ftyp" or data[:4] == b"\x1a\x45\xdf\xa3" or data[:6] in (b'GIF87a', b'GIF89a')):
        raise VideoInputError("Choose an MP4, MOV, WebM, or animated GIF.")
    with tempfile.TemporaryDirectory(prefix="mobians-extension-") as directory:
        source, output = Path(directory) / "upload.video", Path(directory) / "source.mp4"
        source.write_bytes(data)
        info = normalize_extension_source(source, output)
        if info.frames < EXTENSION_CONTEXT_FRAMES:
            raise VideoInputError("Choose a video at least 1.625 seconds long and no longer than 60 seconds.")
        reader = imageio_ffmpeg.read_frames(str(output), pix_fmt="rgb24", output_params=["-frames:v", "1"])
        try:
            meta = next(reader)
            frame = next(reader)
        finally:
            reader.close()
        png = io.BytesIO()
        Image.frombytes("RGB", meta["size"], frame).save(png, format="PNG")
        thumbnail = normalize_video_frame(png.getvalue())
        return UploadedExtensionMedia(output.read_bytes(), info, thumbnail.thumbnail_bytes, thumbnail.thumbnail_mime_type)


def prepare_extension_guide(source: Path, destination: Path, info: ExtensionMedia, *, continue_audio: bool,
                            context_frames: int = EXTENSION_CONTEXT_FRAMES) -> bool:
    if context_frames not in EXTENSION_SUPPORTED_CONTEXT_FRAMES or info.frames < context_frames:
        raise VideoInputError("The original video is too short to extend.")
    cw, ch = info.canvas
    x, y = info.padding
    temporary = destination.with_name(destination.stem + ".part.mov")
    wav = destination.with_suffix(".wav")
    use_audio = bool(continue_audio and info.has_audio)
    try:
        if use_audio:
            pcm = run_ffmpeg(["-protocol_whitelist", "file,pipe", "-i", source, "-vn", "-map", "0:a:0",
                              "-ac", "2", "-ar", EXTENSION_AUDIO_RATE, "-f", "s16le", "-"], capture=True)
            start_sample = round((info.frames-context_frames)*EXTENSION_AUDIO_RATE/EXTENSION_FPS)
            samples = round(context_frames*EXTENSION_AUDIO_RATE/EXTENSION_FPS)
            tail = pcm[start_sample*4:(start_sample+samples)*4].ljust(samples*4, b"\0")
            with wave.open(str(wav), "wb") as audio:
                audio.setnchannels(2); audio.setsampwidth(2); audio.setframerate(EXTENSION_AUDIO_RATE)
                audio.writeframes(tail)
        seek = max(0, (info.frames-context_frames)/EXTENSION_FPS - .000001)
        args = ["-protocol_whitelist", "file,pipe", "-ss", f"{seek:.6f}", "-i", source]
        if use_audio:
            args += ["-i", wav]
        args += ["-map", "0:v:0", "-vf", f"trim=end_frame={context_frames},setpts=PTS-STARTPTS,pad={cw}:{ch}:{x}:{y}:color=black",
                 "-frames:v", context_frames, "-r", EXTENSION_FPS, "-fps_mode", "cfr", "-video_track_timescale", "24000",
                 "-c:v", "libx264", "-preset", "fast", "-crf", "0", "-pix_fmt", "yuv420p"]
        args += ["-map", "1:a:0", "-c:a", "pcm_s16le"] if use_audio else ["-an"]
        run_ffmpeg(args + ["-f", "mov", temporary])
        guide = probe_extension_media(temporary, validate_source=False)
        if guide.frames != context_frames or (guide.width, guide.height) != (cw, ch) or (use_audio and not guide.has_audio):
            raise VideoInputError("The ending could not be prepared accurately. Try another video.")
        temporary.replace(destination)
        return use_audio
    finally:
        temporary.unlink(missing_ok=True)
        wav.unlink(missing_ok=True)


def build_extension_workflow(*, guide_name: str, info: ExtensionMedia, duration_seconds: int,
                             added_frames: int, context_frames: int, continue_audio: bool,
                             guide_has_audio: bool, prompt: str, audio_prompt: str | None,
                             seed: int, job_id: str, template: dict | None = None,
                             reference_images: list[str] | None = None, scene_reference: str | None = None) -> dict:
    if added_frames <= 0 or added_frames % 17 or context_frames not in EXTENSION_SUPPORTED_CONTEXT_FRAMES:
        raise VideoInputError("The extension frame plan is invalid.")
    images = reference_images or []
    if len(images) > EXTENSION_MAX_REFERENCE_IMAGES or (images and not scene_reference):
        raise VideoInputError("The extension reference plan is invalid.")
    conditioning_id = "136" if images else "164"
    graph = build_minimax_h3_workflow(first_input_name=None if images else "unused.png", prompt=prompt, audio_prompt=None,
              generation_mode="ref2v" if images else "fl2v",
              reference_images=[*images, scene_reference] if images else None,
              duration_seconds=duration_seconds, aspect_ratio="square", seed=seed,
              job_id=f"extensions/{job_id}/raw", disable_sound=not continue_audio, template=template)
    # Reference loaders use 200+, so move them before attaching guide nodes.
    if images:
        for index in range(len(images) + 1):
            old, new = str(200 + index), str(300 + index)
            graph[new] = graph.pop(old)
            graph[conditioning_id]["inputs"][f"ref_images.ref_image_{index}"] = [new, 0]
    conditioning = graph[conditioning_id]["inputs"]
    conditioning.pop("first_frame", None); conditioning.pop("last_frame", None)
    conditioning["width"], conditioning["height"] = info.canvas
    conditioning["length"] = context_frames + added_frames
    conditioning["prompt"] = ("Continue from the provided ending in one continuous shot. Keep the same subjects, scene, "
        "framing and motion unless the new action changes them.\nNext action: " + prompt)
    if images:
        conditioning["ref_image_size"] = "match"
        conditioning["prompt"] = (
            "Continue directly from the supplied video ending. The ending guide defines the current scene, "
            "camera, lighting and motion. Use the user's reference pictures for the characters, objects or "
            "settings requested in the next action; they are appearance references, not fixed poses or frames. "
            f"<Picture {len(images) + 1}> shows the current scene at the video ending. Preserve its setting, "
            "background, lighting and visual style unless the next action explicitly changes them. "
            "A character returning should enter this existing scene naturally. Do not copy reference-image "
            "backgrounds, captions or character-sheet layouts.\nNext action: " + prompt)
    if continue_audio:
        direction = audio_prompt or ("Continue the original ambience and music naturally. Do not add spoken dialogue "
                                     "or narration unless the new action explicitly requests it.")
        conditioning["prompt"] += "\n\nAudio: " + direction + "\nDo not add unrelated speech or narration."
    graph["200"] = dict(class_type="LoadVideo", inputs=dict(file=guide_name))
    graph["201"] = dict(class_type="GetVideoComponents", inputs=dict(video=["200", 0]))
    guide = dict(positive=[conditioning_id, 0], latent=[conditioning_id, 1], frame_idx=0, vae=["119", 0], image=["201", 0])
    if continue_audio and guide_has_audio:
        guide.update(audio_vae=["120", 0], audio=["201", 1])
    graph["202"] = dict(class_type="MiniMaxH3AddGuide", inputs=guide)
    graph["126"]["inputs"]["conditioning"] = ["202", 0]
    reached: set[str] = set()
    def visit(node: str) -> None:
        if node in reached: return
        reached.add(node)
        for value in graph[node]["inputs"].values():
            if isinstance(value, list): visit(value[0])
    visit("92")
    return {key: value for key, value in graph.items() if key in reached}


def join_extension(source: Path, generated: Path, destination: Path, info: ExtensionMedia, *,
                   added_frames: int, context_frames: int, continue_audio: bool) -> ExtensionMedia:
    expected = info.frames + added_frames
    if destination.is_file():
        existing = probe_extension_media(destination, validate_source=False)
        if existing.frames == expected and (existing.width, existing.height) == (info.width, info.height):
            if existing.has_audio == continue_audio:
                return existing
            # Recover an already joined output from the older suffix-only mute
            # behavior without regenerating or retaining its original audio.
            if not continue_audio:
                muted = destination.with_name(destination.stem + ".mute.part.mp4")
                try:
                    run_ffmpeg(["-i", destination, "-map", "0:v:0", "-c:v", "copy", "-an", "-movflags", "+faststart", muted])
                    muted.replace(destination)
                    return probe_extension_media(destination, validate_source=False)
                finally:
                    muted.unlink(missing_ok=True)
        raise VideoInputError("An incomplete extension output needs recovery.")
    raw = probe_extension_media(generated, validate_source=False)
    if raw.frames != context_frames+added_frames or (raw.width, raw.height) != info.canvas:
        raise VideoInputError("The generator returned an unexpected extension length or resolution.")
    if continue_audio and not raw.has_audio:
        raise VideoInputError("The generator did not return the requested audio.")
    x, y = info.padding
    filters = [f"[0:v]trim=end_frame={info.frames},setpts=PTS-STARTPTS[v0]",
               f"[1:v]trim=start_frame={context_frames}:end_frame={raw.frames},crop={info.width}:{info.height}:{x}:{y},setpts=PTS-STARTPTS[v1]",
               "[v0][v1]concat=n=2:v=1:a=0[v]"]
    has_audio = continue_audio
    rate = EXTENSION_AUDIO_RATE
    source_samples = round(info.frames*rate/EXTENSION_FPS)
    context_samples = round(context_frames*rate/EXTENSION_FPS)
    # Derive total samples from the final timeline so repeated extensions cannot
    # accumulate independent per-segment rounding errors.
    total_samples = round(expected*rate/EXTENSION_FPS)
    added_samples = total_samples-source_samples
    fade = round(EXTENSION_BLEND_MS/1000*rate)
    if has_audio:
        if info.has_audio:
            filters.append(f"[0:a]aresample={rate},atrim=end_sample={source_samples},apad=whole_len={source_samples},asetpts=PTS-STARTPTS,aformat=channel_layouts=stereo[a0]")
        else:
            filters.append(f"anullsrc=r={rate}:cl=stereo,atrim=end_sample={source_samples}[a0]")
        filters.append(f"[1:a]aresample={rate},atrim=start_sample={context_samples-fade},asetpts=PTS-STARTPTS,apad=whole_len={added_samples+fade},atrim=end_sample={added_samples+fade},aformat=channel_layouts=stereo[a1]")
        filters.append(f"[a0][a1]acrossfade=ns={fade}:c1=tri:c2=tri,atrim=end_sample={total_samples}[a]")
    temporary = destination.with_name(destination.stem + ".part.mp4")
    try:
        args = ["-protocol_whitelist", "file,pipe", "-i", source, "-i", generated,
                "-filter_complex", ";".join(filters), "-map", "[v]"]
        args += ["-map", "[a]", "-c:a", "aac", "-ar", rate, "-ac", "2"] if has_audio else ["-an"]
        args += ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                 "-frames:v", expected, "-r", EXTENSION_FPS, "-fps_mode", "cfr", "-video_track_timescale", "24000",
                 "-map_metadata", "-1", "-movflags", "+faststart", temporary]
        run_ffmpeg(args)
        output = probe_extension_media(temporary, validate_source=False)
        if output.frames != expected or output.has_audio != has_audio or (output.width, output.height) != (info.width, info.height):
            raise VideoInputError("The combined video could not be verified.")
        temporary.replace(destination)
        return output
    finally:
        temporary.unlink(missing_ok=True)
