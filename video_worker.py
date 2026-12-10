"""Dedicated MiniMax H3 queue worker intended to run beside ComfyUI.

The web backend owns authentication, charging, and media authorization. This
single worker owns ComfyUI submission and local-file lifecycle so multiple web
processes can safely serve one FIFO queue without duplicating generations.
"""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import os
import shutil
import signal
import subprocess
import sys
import uuid
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import aiohttp
import psycopg_pool
from dotenv import load_dotenv
from psycopg.rows import dict_row
from PIL import Image

from video_core import build_minimax_h3_workflow, load_workflow_template
from video_original_audio import replace_generated_audio, prepare_audio_guidance, verify_guided_output
from video_watermark import watermark_generated_video
from video_extension_core import (ExtensionMedia, build_extension_workflow, normalize_extension_source,
    prepare_extension_guide, probe_extension_media, join_extension, run_ffmpeg)


load_dotenv()


logging.basicConfig(
    level=getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("mobians.video_worker")

COMFY_BASE_URL = (os.environ.get("COMFYUI_BASE_URL") or "http://127.0.0.1:8188").rstrip("/")
COMFY_OUTPUT_ROOT = Path(os.environ.get("COMFYUI_OUTPUT_DIR") or r"D:\ComfyUI\output").resolve()
COMFY_INPUT_ROOT = Path(os.environ.get("COMFYUI_INPUT_DIR") or r"D:\ComfyUI\input").resolve()
POLL_SECONDS = max(1.0, float(os.environ.get("VIDEO_WORKER_POLL_SECONDS", "3")))
HEARTBEAT_SECONDS = max(2.0, float(os.environ.get("VIDEO_WORKER_HEARTBEAT_SECONDS", "5")))
GENERATION_TIMEOUT_SECONDS = max(300.0, float(os.environ.get("VIDEO_GENERATION_TIMEOUT_SECONDS", "7200")))
MIN_DISK_BYTES = max(1, int(os.environ.get("VIDEO_MIN_FREE_BYTES", str(20 * 1024**3))))
VIDEO_JOB_ENV = (os.environ.get("VIDEO_JOB_ENV") or "production").strip().lower()
WORKER_LOCK_ID = 486_433_003

EXPECTED_MODELS = {
    "minimax_h3_hybrid_fl2va_ref2va_b30-49-int8.safetensors",
    "minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors",
    "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "minimax_h3_video_vae_int8_convrot.safetensors",
    "minimax_h3_audio_vae_fp32.safetensors",
}


def _dsn() -> str:
    explicit = os.environ.get("DATABASE_URL") or os.environ.get("VIDEO_DATABASE_URL")
    if explicit:
        return explicit
    return (
        f"host={os.environ.get('DBHOST')} dbname='{os.environ.get('DBNAME')}' "
        f"user={os.environ.get('DBUSER')} password={os.environ.get('DBPASS')} "
        "application_name=mobians_video_worker keepalives=1 keepalives_idle=30 "
        "keepalives_interval=10 keepalives_count=3 "
        "options='-c idle_in_transaction_session_timeout=30000 -c statement_timeout=60000'"
    )


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _safe_local_path(root: Path, subfolder: str | None, filename: str) -> Path:
    candidate = (root / (subfolder or "") / filename).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("ComfyUI returned a path outside the configured storage sandbox") from exc
    return candidate


def _video_output(history: Any) -> dict[str, str] | None:
    if not isinstance(history, dict) or not isinstance(history.get("outputs"), dict):
        return None
    candidates: list[dict[str, Any]] = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            if value.get("filename"):
                candidates.append(value)
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    # Every video workflow saves its result through SaveVideo node 92.
    # LoadVideo also returns video previews in history, but those are inputs.
    visit(history["outputs"].get("92"))
    video_extensions = {".mp4", ".webm", ".mov", ".mkv"}
    for item in candidates:
        filename = str(item.get("filename") or "")
        if item.get("type") == "output" and Path(filename).suffix.lower() in video_extensions:
            return {
                "filename": filename,
                "subfolder": str(item.get("subfolder") or ""),
                "type": "output",
            }
    return None


def _gif_conversion_status() -> tuple[str | None, str]:
    install_command = f'"{sys.executable}" -m pip install "imageio-ffmpeg>=0.6.0"'
    try:
        import imageio_ffmpeg
    except ImportError:
        return None, f"GIF conversion dependency is missing. Run: {install_command}"

    try:
        executable = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
    except Exception as exc:
        return None, f"GIF conversion executable could not be resolved: {exc}"
    if not executable.is_file():
        return None, f"GIF conversion executable was not found at {executable}"
    return str(executable), f"GIF conversion ready at {executable}"


class VideoWorker:
    def __init__(self) -> None:
        self.pool = psycopg_pool.AsyncConnectionPool(
            _dsn(), min_size=1, max_size=3, timeout=10, open=False
        )
        self.lock_connection: Any = None
        self.http: aiohttp.ClientSession | None = None
        self.stop_event = asyncio.Event()
        self.current_job_id: str | None = None
        self.worker_status = "starting"
        self.worker_message = "Starting video worker"
        self.disk_free_bytes: int | None = None
        self.disk_total_bytes: int | None = None
        self.template = load_workflow_template()
        logger.info(
            "Video workflow: steps=%s sampler=%s scheduler=%s lora=%s strength=%s",
            self.template["124"]["inputs"]["steps"],
            self.template["123"]["inputs"]["sampler_name"],
            self.template["124"]["inputs"]["scheduler"],
            self.template["143"]["inputs"]["lora_name"],
            self.template["143"]["inputs"]["strength_model"],
        )
        self.health_valid_until = 0.0
        self.extension_ready = False
        self.original_audio_guidance_ready = False

    async def start(self) -> None:
        await self.pool.open()
        self.http = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, connect=10, sock_read=60), trust_env=True
        )
        if not await self._take_singleton_lock():
            raise RuntimeError("Another MiniMax H3 video worker already holds the database lock")
        await self.cleanup_expired_files()
        try:
            await self.reconcile_processing_jobs()
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            logger.warning("Startup reconciliation deferred until ComfyUI returns: %s", exc)
        heartbeat = asyncio.create_task(self.heartbeat_loop())
        cleanup = asyncio.create_task(self.cleanup_loop())
        try:
            await self.work_loop()
        finally:
            heartbeat.cancel()
            cleanup.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat
            with suppress(asyncio.CancelledError):
                await cleanup
            await self._publish_heartbeat("offline", "Video worker stopped")
            if self.http:
                await self.http.close()
            if self.lock_connection is not None:
                await self.pool.putconn(self.lock_connection)
            await self.pool.close()

    async def _take_singleton_lock(self) -> bool:
        # Session-level advisory locks are connection-scoped, so keep this pool
        # connection checked out for the full worker lifetime.
        self.lock_connection = await self.pool.getconn()
        async with self.lock_connection.cursor() as cur:
            await cur.execute("SELECT pg_try_advisory_lock(%s)", (WORKER_LOCK_ID,))
            row = await cur.fetchone()
        await self.lock_connection.commit()
        if not row or not row[0]:
            await self.pool.putconn(self.lock_connection)
            self.lock_connection = None
            return False
        return True

    def request_stop(self) -> None:
        self.stop_event.set()

    def _storage_status(self) -> tuple[bool, str]:
        try:
            COMFY_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
            usage = shutil.disk_usage(COMFY_OUTPUT_ROOT)
            self.disk_free_bytes = usage.free
            self.disk_total_bytes = usage.total
            minimum = max(MIN_DISK_BYTES, int(usage.total * 0.10))
            if usage.free < minimum:
                return False, f"Low disk space: {usage.free / 1024**3:.1f} GB free; {minimum / 1024**3:.1f} GB required"
            return True, f"{usage.free / 1024**3:.1f} GB available"
        except OSError as exc:
            self.disk_free_bytes = None
            self.disk_total_bytes = None
            return False, f"Output storage unavailable: {exc}"

    async def _publish_heartbeat(self, status: str | None = None, message: str | None = None) -> None:
        previous_status = self.worker_status
        if status:
            self.worker_status = status
        if message is not None:
            self.worker_message = message[:500]
        if self.worker_status != previous_status:
            unhealthy = {"offline", "low_storage"}
            if self.worker_status in unhealthy:
                logger.error("Video service unavailable (%s): %s", self.worker_status, self.worker_message)
            elif previous_status in unhealthy:
                logger.info("Video service recovered (%s): %s", self.worker_status, self.worker_message)
        try:
            async with self.pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        UPDATE video_service_state
                        SET worker_heartbeat_at = NOW(), worker_status = %s,
                            worker_message = %s, current_job_id = %s,
                            disk_free_bytes = %s, disk_total_bytes = %s, updated_at = NOW(),
                            extension_heartbeat_at = CASE WHEN %s THEN NOW() ELSE NULL END,
                            extension_v2_heartbeat_at = CASE WHEN %s THEN NOW() ELSE NULL END,
                            extension_output_heartbeat_at = CASE WHEN %s THEN NOW() ELSE NULL END,
                            original_audio_heartbeat_at = NOW(),
                            original_audio_guidance_heartbeat_at = CASE WHEN %s THEN NOW() ELSE NULL END,
                            original_audio_guidance_version = %s,
                            ref2v_short_heartbeat_at = NOW()
                        WHERE id = 1
                        """,
                        (
                            self.worker_status,
                            self.worker_message,
                            self.current_job_id,
                            self.disk_free_bytes,
                            self.disk_total_bytes,
                            bool(getattr(self, "extension_ready", False)),
                            bool(getattr(self, "extension_ready", False)),
                            bool(getattr(self, "extension_ready", False)),
                            bool(getattr(self, "original_audio_guidance_ready", False)),
                            int(bool(getattr(self, "original_audio_guidance_ready", False))),
                        ),
                    )
                    if self.current_job_id:
                        await cur.execute(
                            """
                            UPDATE video_generation_queue
                            SET worker_heartbeat_at = NOW(), updated_at = NOW()
                            WHERE id = %s AND status = 'processing'
                            """,
                            (self.current_job_id,),
                        )
                await conn.commit()
        except Exception as exc:
            logger.warning("Could not publish worker heartbeat: %s", exc)

    async def heartbeat_loop(self) -> None:
        while not self.stop_event.is_set():
            storage_ok, storage_message = self._storage_status()
            if not storage_ok and not self.current_job_id:
                await self._publish_heartbeat("low_storage", storage_message)
            else:
                # Storage telemetry must not erase the dependency failure that
                # explains why a live worker cannot accept jobs.
                await self._publish_heartbeat()
            try:
                await asyncio.wait_for(self.stop_event.wait(), timeout=HEARTBEAT_SECONDS)
            except asyncio.TimeoutError:
                pass

    async def _desired_state(self) -> str:
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT desired_state FROM video_service_state WHERE id = 1")
                row = await cur.fetchone()
        return str(row[0] if row else "maintenance")

    async def comfy_health(self, *, force: bool = False) -> tuple[bool, str]:
        assert self.http is not None
        gif_executable, gif_message = _gif_conversion_status()
        if not gif_executable:
            return False, gif_message
        now = asyncio.get_running_loop().time()
        if not force and now < self.health_valid_until:
            return True, "ComfyUI nodes, models, and GIF conversion validated"
        self.original_audio_guidance_ready = False
        try:
            async with self.http.get(f"{COMFY_BASE_URL}/system_stats") as response:
                if response.status != 200:
                    return False, f"ComfyUI system_stats returned HTTP {response.status}"
                await response.read()
            async with self.http.get(f"{COMFY_BASE_URL}/object_info") as response:
                if response.status != 200:
                    return False, f"ComfyUI object_info returned HTTP {response.status}"
                object_info = await response.json()
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            return False, f"ComfyUI offline: {exc}"

        required_nodes = set()
        for mode in ("fl2v", "ref2v"):
            sample = build_minimax_h3_workflow(
                generation_mode=mode, first_input_name="first.png" if mode == "fl2v" else None,
                reference_images=["reference.png"] if mode == "ref2v" else None,
                reference_videos=[{"name": "reference.mp4", "use_audio": True}] if mode == "ref2v" else None,
                prompt="Health check", audio_prompt=None, duration_seconds=5,
                aspect_ratio="square", seed=0, job_id="health", template=self.template,
            )
            required_nodes.update(node["class_type"] for node in sample.values())
        missing_nodes = sorted(required_nodes.difference(object_info))
        if missing_nodes:
            return False, "Missing ComfyUI nodes: " + ", ".join(missing_nodes)
        serialized = json.dumps(object_info)
        missing_models = sorted(model for model in EXPECTED_MODELS if model not in serialized)
        if missing_models:
            return False, "Missing workflow models: " + ", ".join(missing_models)
        self.extension_ready = "MiniMaxH3AddGuide" in object_info
        guidance = build_minimax_h3_workflow(generation_mode="ref2v", reference_videos=[{"name": "reference.mp4"}],
            original_audio_name="audio.wav", original_audio_reference=0, prompt="Health check", audio_prompt=None,
            duration_seconds=5, aspect_ratio="square", seed=0, job_id="health", template=self.template)
        self.original_audio_guidance_ready = all(node["class_type"] in object_info for node in guidance.values())
        self.health_valid_until = now + 60
        return True, "ComfyUI nodes, models, and GIF conversion validated"

    async def _claim_job(self) -> dict[str, Any] | None:
        env_filter = ""
        if VIDEO_JOB_ENV == "production":
            env_filter = "AND is_dev_job = FALSE"
        elif VIDEO_JOB_ENV == "development":
            env_filter = "AND is_dev_job = TRUE"
        if not getattr(self, "extension_ready", False):
            env_filter += " AND generation_mode <> 'extend'"
        if not getattr(self, "original_audio_guidance_ready", False):
            env_filter += " AND NOT original_audio_guidance"
        sql = f"""
            UPDATE video_generation_queue
            SET status = 'processing', started_at = COALESCE(started_at, NOW()),
                worker_heartbeat_at = NOW(), progress = GREATEST(progress, 1), updated_at = NOW()
            WHERE id = (
                SELECT id FROM video_generation_queue
                WHERE status = 'pending' {env_filter}
                ORDER BY create_date, id
                LIMIT 1
                FOR UPDATE SKIP LOCKED
            )
            RETURNING *
        """
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(sql)
                row = await cur.fetchone()
            await conn.commit()
        return dict(row) if row else None

    async def _queue_empty(self) -> bool:
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT NOT EXISTS (SELECT 1 FROM video_generation_queue WHERE status IN ('pending', 'processing'))"
                )
                row = await cur.fetchone()
        return bool(row and row[0])

    async def _has_processing_jobs(self) -> bool:
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT EXISTS (SELECT 1 FROM video_generation_queue WHERE status = 'processing')"
                )
                row = await cur.fetchone()
        return bool(row and row[0])

    async def _finish_drain_if_empty(self) -> None:
        if await self._desired_state() == "draining" and await self._queue_empty():
            async with self.pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        UPDATE video_service_state
                        SET desired_state = 'maintenance', updated_at = NOW()
                        WHERE id = 1 AND desired_state = 'draining'
                        """
                    )
                await conn.commit()

    async def work_loop(self) -> None:
        while not self.stop_event.is_set():
            desired_state = await self._desired_state()
            if desired_state == "maintenance":
                await self._publish_heartbeat("idle", "Video service is in maintenance")
                await self._wait_poll()
                continue

            storage_ok, storage_message = self._storage_status()
            if not storage_ok:
                await self._publish_heartbeat("low_storage", storage_message)
                await self._wait_poll()
                continue

            healthy, health_message = await self.comfy_health()
            if not healthy:
                await self._publish_heartbeat("offline", health_message)
                await self._wait_poll()
                continue

            if await self._has_processing_jobs():
                try:
                    await self.reconcile_processing_jobs(skip_health_check=True)
                except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                    await self._publish_heartbeat("offline", f"Waiting to recover video jobs: {exc}")
                    await self._wait_poll()
                    continue
                if await self._has_processing_jobs():
                    await self._wait_poll()
                    continue

            job = await self._claim_job()
            if not job:
                await self._finish_drain_if_empty()
                await self._publish_heartbeat("idle", "Ready for video jobs")
                await self._wait_poll()
                continue

            self.current_job_id = str(job["id"])
            await self._publish_heartbeat("processing", "Generating video")
            try:
                await self.process_job(job)
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                # The job remains processing through a transient outage. On the
                # next healthy startup/recovery pass, Comfy history is reconciled.
                logger.warning("ComfyUI connection lost for job %s: %s", self.current_job_id, exc)
                await self._publish_heartbeat("offline", f"ComfyUI connection lost: {exc}")
            except Exception as exc:
                logger.exception("Video job %s failed", self.current_job_id)
                await self.fail_job(self.current_job_id, str(exc))
            finally:
                self.current_job_id = None
                await self._finish_drain_if_empty()

    async def _wait_poll(self) -> None:
        try:
            await asyncio.wait_for(self.stop_event.wait(), timeout=POLL_SECONDS)
        except asyncio.TimeoutError:
            pass

    async def upload_frame(self, job_id: str, frame_name: str, data: bytes, mime_type: str = "image/png") -> str:
        assert self.http is not None
        extension = "mp4" if mime_type == "video/mp4" else "png"
        filename = f"{job_id}_{frame_name}.{extension}"
        form = aiohttp.FormData()
        form.add_field("image", data, filename=filename, content_type=mime_type)
        form.add_field("type", "input")
        form.add_field("subfolder", "mobians_video")
        form.add_field("overwrite", "true")
        async with self.http.post(f"{COMFY_BASE_URL}/upload/image", data=form) as response:
            payload = await response.json(content_type=None)
            if response.status not in {200, 201}:
                raise RuntimeError(f"ComfyUI frame upload failed ({response.status}): {payload}")
        name = str(payload.get("name") or Path(filename).name)
        subfolder = str(payload.get("subfolder") or "")
        return f"{subfolder}/{name}".strip("/").replace("\\", "/")

    async def reference_inputs(self, job_id: str) -> list[dict[str, Any]]:
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute("SELECT * FROM video_generation_references WHERE job_id = %s ORDER BY kind, position", (job_id,))
                return [dict(row) for row in await cur.fetchall()]

    async def extension_inputs(self, job_id: str) -> dict[str, Any]:
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute("SELECT * FROM video_generation_extensions WHERE job_id=%s", (job_id,))
                row = await cur.fetchone()
        if not row:
            raise RuntimeError("Extension source information is missing")
        return dict(row)

    def _extension_input_folder(self, job_id: str) -> Path:
        job_id = str(uuid.UUID(job_id))
        folder = _safe_local_path(COMFY_INPUT_ROOT, "video_extensions", job_id)
        if folder.parent != (COMFY_INPUT_ROOT / "video_extensions").resolve() or folder.name != job_id:
            raise ValueError("Extension input directory is outside its job sandbox")
        return folder

    def _extension_output_folder(self, job_id: str) -> Path:
        job_id = str(uuid.UUID(job_id))
        folder = _safe_local_path(COMFY_OUTPUT_ROOT, "video/MiniMax_H3/extensions", job_id)
        if folder.parent != (COMFY_OUTPUT_ROOT / "video/MiniMax_H3/extensions").resolve() or folder.name != job_id:
            raise ValueError("Extension output directory is outside its job sandbox")
        return folder

    async def prepare_extension_inputs(self, job: dict[str, Any]) -> tuple[dict, ExtensionMedia, str, bool]:
        job_id = str(job["id"])
        extension = await self.extension_inputs(job_id)
        folder = self._extension_input_folder(job_id)
        folder.mkdir(parents=True, exist_ok=True)
        source_path = folder / "source.mp4"
        if extension.get("source_input_name") and source_path.is_file():
            info = await asyncio.to_thread(probe_extension_media, source_path)
        elif extension.get("source_media"):
            temporary = folder / "source.part.mp4"
            temporary.write_bytes(bytes(extension["source_media"]))
            info = await asyncio.to_thread(probe_extension_media, temporary)
            temporary.replace(source_path)
        elif extension.get("source_job_id"):
            async with self.pool.connection() as conn:
                async with conn.cursor(row_factory=dict_row) as cur:
                    await cur.execute("SELECT * FROM video_generation_queue WHERE id=%s AND user_id=%s", (extension["source_job_id"],job["user_id"]))
                    original = await cur.fetchone()
            # Expired timestamps are allowed here: booking pinned this completed
            # source before expiration, and cleanup honors active descendants.
            if not original or original["status"] != "completed" or not original.get("output_filename"):
                raise RuntimeError("The original video is no longer available")
            original_path = _safe_local_path(COMFY_OUTPUT_ROOT, original.get("output_subfolder"), original["output_filename"])
            info = await asyncio.to_thread(normalize_extension_source, original_path, source_path, allow_copy=True)
        else:
            raise RuntimeError("The extension has no recoverable source video")
        relative_source = source_path.relative_to(COMFY_INPUT_ROOT).as_posix()
        async with self.pool.connection() as conn:
            await conn.execute("""UPDATE video_generation_extensions SET source_input_name=%s,source_media=NULL,
                source_frame_count=%s,source_width=%s,source_height=%s,source_has_audio=%s WHERE job_id=%s""",
                (relative_source,info.frames,info.width,info.height,info.has_audio,job_id))
            await conn.execute("UPDATE video_generation_queue SET width=%s,height=%s,output_frame_count=%s WHERE id=%s AND status='processing'",
                (info.width,info.height,info.frames+extension["added_frame_count"],job_id))
            await conn.commit()
        extension["source_input_name"] = relative_source
        guide = folder / "guide.mov"
        guide_audio = await asyncio.to_thread(prepare_extension_guide, source_path, guide, info,
            continue_audio=not job.get("disable_sound"), context_frames=extension["context_frame_count"])
        return extension, info, guide.relative_to(COMFY_INPUT_ROOT).as_posix(), guide_audio

    async def prepare_extension_output(self, job: dict, output: dict) -> dict:
        extension = await self.extension_inputs(str(job["id"]))
        info = ExtensionMedia(extension["source_width"],extension["source_height"],
                              extension["source_frame_count"],extension["source_has_audio"])
        folder = self._extension_output_folder(str(job["id"]))
        folder.mkdir(parents=True, exist_ok=True)
        gif_output = job.get("output_format") == "gif"
        if gif_output and (folder / "complete.gif").is_file():
            return await asyncio.to_thread(self.verify_extension_gif, folder / "complete.gif", info,
                                           extension["added_frame_count"])
        if not extension.get("source_input_name"):
            raise RuntimeError("The prepared extension source is unavailable")
        source = _safe_local_path(COMFY_INPUT_ROOT, None, extension["source_input_name"])
        raw = _safe_local_path(COMFY_OUTPUT_ROOT, output.get("subfolder"), output["filename"])
        destination = folder / "complete.mp4"
        await self.update_progress(str(job["id"]), 97)
        merged = await asyncio.to_thread(join_extension, source, raw, destination, info,
            added_frames=extension["added_frame_count"], context_frames=extension["context_frame_count"],
            continue_audio=not job.get("disable_sound") and not gif_output)
        result = dict(filename=destination.name,subfolder=folder.relative_to(COMFY_OUTPUT_ROOT).as_posix(),type="output",
                    frame_count=merged.frames,width=merged.width,height=merged.height,has_audio=merged.has_audio)
        if gif_output:
            await self.convert_gif_output(job, result)
            return await asyncio.to_thread(self.verify_extension_gif, folder / "complete.gif", info,
                                           extension["added_frame_count"])
        return result

    def verify_extension_gif(self, path: Path, source: ExtensionMedia, added_frames: int) -> dict:
        # Queue frame counts describe a 24 fps timeline, including GIF outputs.
        # Use the GIF's actual delays so it can be selected as a source again.
        duration_ms = 0
        with Image.open(path) as gif:
            if gif.format != "GIF" or gif.size != (source.width, source.height):
                raise RuntimeError("The combined GIF has an unexpected format or resolution")
            for frame in range(gif.n_frames):
                gif.seek(frame)
                gif.load()
                duration_ms += gif.info.get("duration", 0)
        frames = round(duration_ms * 24 / 1000)
        if abs(frames - source.frames - added_frames) > 2 or duration_ms <= 0:
            raise RuntimeError("The combined GIF has an unexpected duration")
        return dict(filename=path.name,subfolder=path.parent.relative_to(COMFY_OUTPUT_ROOT).as_posix(),
                    type="output",frame_count=frames,width=source.width,height=source.height,has_audio=False)

    def cleanup_extension_files(self, job_id: str, *, expired: bool = False) -> None:
        # These UUID directories are resolved under the configured media roots;
        # neither original/parent files nor client filenames are deletion targets.
        inputs = self._extension_input_folder(job_id)
        if inputs.exists():
            shutil.rmtree(inputs)
        outputs = self._extension_output_folder(job_id)
        if outputs.exists():
            if expired:
                shutil.rmtree(outputs)
            else:
                for path in outputs.glob("raw*.mp4"):
                    path.unlink(missing_ok=True)

    async def prepare_reference_inputs(self, job: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
        job_id = str(job["id"])
        reference_images: list[str] = []
        reference_videos: list[dict[str, Any]] = []
        references = await self.reference_inputs(job_id)
        if len(references) != int(job.get("reference_image_count") or 0) + int(job.get("reference_video_count") or 0):
            raise RuntimeError("Reference media is missing")
        for reference in references:
            if not reference.get("media"):
                raise RuntimeError("Reference media data is missing")
            selected = (bool(job.get("original_audio_guidance")) and reference["kind"] == "video"
                        and reference["position"] == job.get("original_audio_reference"))
            if selected:
                video, _ = await asyncio.to_thread(prepare_audio_guidance, bytes(reference["media"]),
                    bytes(job.get("original_audio") or b""), self._audio_guidance_folder(job_id), int(job["output_frame_count"]))
                name = video.relative_to(COMFY_INPUT_ROOT).as_posix()
            else:
                name = await self.upload_frame(job_id, f"ref_{reference['kind']}_{reference['position']}",
                                               bytes(reference["media"]), reference["mime_type"])
            # Retain source bytes until ComfyUI accepts the prompt, so a
            # restart during upload can recover the job.
            async with self.pool.connection() as conn:
                await conn.execute("UPDATE video_generation_references SET input_name = %s WHERE job_id = %s AND kind = %s AND position = %s",
                                   (name, job_id, reference["kind"], reference["position"]))
            if reference["kind"] == "image":
                reference_images.append(name)
            else:
                reference_videos.append({"name": name, "use_audio": bool(reference["use_audio"])})

        return reference_images, reference_videos

    def _audio_guidance_folder(self, job_id: str) -> Path:
        return _safe_local_path(COMFY_INPUT_ROOT, "video_audio_guidance", str(uuid.UUID(job_id)))

    def cleanup_audio_guidance(self, job_id: str) -> None:
        folder = self._audio_guidance_folder(job_id)
        # The UUID path is resolved and checked against COMFY_INPUT_ROOT above.
        if folder.exists():
            shutil.rmtree(folder)

    async def process_job(self, job: dict[str, Any]) -> None:
        job_id = str(job["id"])
        mode = job.get("generation_mode") or "fl2v"
        first_name = last_name = None
        reference_images: list[str] = []
        reference_videos: list[dict[str, Any]] = []
        if mode in {"ref2v", "extend"}:
            reference_images, reference_videos = await self.prepare_reference_inputs(job)
        if mode == "extend":
            if reference_videos:
                raise RuntimeError("Extensions only support reference images")
            extension, info, guide, guide_audio = await self.prepare_extension_inputs(job)
            scene_name = None
            if reference_images:
                folder = self._extension_input_folder(job_id)
                scene = folder / "scene.png"
                await asyncio.to_thread(run_ffmpeg, ["-protocol_whitelist", "file,pipe", "-i", folder / "source.mp4",
                    "-vf", f"select=eq(n\\,{info.frames - 1})", "-frames:v", 1, scene])
                scene_name = scene.relative_to(COMFY_INPUT_ROOT).as_posix()
            workflow = build_extension_workflow(guide_name=guide,info=info,duration_seconds=job["duration_seconds"],
                added_frames=extension["added_frame_count"],context_frames=extension["context_frame_count"],
                continue_audio=not job.get("disable_sound"),guide_has_audio=guide_audio,
                prompt=job["prompt"],audio_prompt=job.get("audio_prompt"),seed=job["seed"],job_id=job_id,template=self.template,
                reference_images=reference_images,scene_reference=scene_name)
            prompt_id, client_id = await self.submit_prompt(job_id,workflow,None,None)
            history = await self.wait_for_prompt(job_id,prompt_id,client_id)
            output = _video_output(history)
            if not output:
                raise RuntimeError("ComfyUI completed without returning an extension")
            await self.complete_job(job_id, await self.prepare_extension_output(job,output))
            return
        if mode == "fl2v":
            if not job.get("first_frame"):
                raise RuntimeError("First-frame data is missing")
            first_name = await self.upload_frame(job_id, "first", bytes(job["first_frame"]))
            async with self.pool.connection() as conn:
                await conn.execute("UPDATE video_generation_queue SET first_input_name = %s WHERE id = %s", (first_name, job_id))
            if job.get("last_frame"):
                last_name = await self.upload_frame(job_id, "last", bytes(job["last_frame"]))
                async with self.pool.connection() as conn:
                    await conn.execute("UPDATE video_generation_queue SET last_input_name = %s WHERE id = %s", (last_name, job_id))

        workflow = build_minimax_h3_workflow(
            generation_mode=mode,
            reference_images=reference_images,
            reference_videos=reference_videos,
            first_input_name=first_name,
            last_input_name=last_name,
            prompt=str(job["prompt"]),
            audio_prompt=job.get("audio_prompt"),
            duration_seconds=int(job["duration_seconds"]),
            aspect_ratio=str(job["aspect_ratio"]),
            seed=int(job["seed"]),
            job_id=job_id,
            disable_sound=bool(job.get("disable_sound")) or (
                job.get("original_audio_reference") is not None and not job.get("original_audio_guidance")),
            original_audio_name=(self._audio_guidance_folder(job_id) / "audio.wav").relative_to(COMFY_INPUT_ROOT).as_posix()
                if job.get("original_audio_guidance") else None,
            original_audio_reference=job.get("original_audio_reference") if job.get("original_audio_guidance") else None,
            output_frame_count=job.get("output_frame_count") if job.get("original_audio_guidance") else None,
            template=self.template,
        )
        prompt_id, client_id = await self.submit_prompt(job_id, workflow, first_name, last_name)
        history = await self.wait_for_prompt(job_id, prompt_id, client_id)
        output = _video_output(history)
        if not output:
            raise RuntimeError("ComfyUI completed without returning a video output")
        output = await self.prepare_output(job, output)
        await self.complete_job(job_id, output)

    async def prepare_output(self, job: dict[str, Any], output: dict[str, str]) -> dict[str, str]:
        if job.get("generation_mode") == "extend":
            return await self.prepare_extension_output(job, output)
        if job.get("generation_mode") == "ref2v":
            output = await self.watermark_reference_output(job, output)
            if job.get("original_audio_reference") is not None:
                output = await self.original_audio_output(job, output)
        if str(job.get("output_format") or "video") != "gif":
            return output
        return await self.convert_gif_output(job, output)

    async def original_audio_output(self, job: dict[str, Any], output: dict) -> dict:
        source = _safe_local_path(COMFY_OUTPUT_ROOT, output.get("subfolder"), output["filename"])
        destination = source.with_name(f"{source.stem}.original-audio.mp4")
        if not (destination.is_file() and destination.stat().st_size):
            async with self.pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("SELECT original_audio FROM video_generation_queue WHERE id=%s", (str(job["id"]),))
                    row = await cur.fetchone()
            if not row or not row[0]:
                raise RuntimeError("The original soundtrack is missing; the job cannot use generated audio instead.")
            await self.update_progress(str(job["id"]), 98)
            await asyncio.to_thread(replace_generated_audio, source, destination, bytes(row[0]))
        source.unlink(missing_ok=True)
        result = {**output, "filename": destination.name, "has_audio": True}
        if job.get("original_audio_guidance"):
            result["frame_count"] = await asyncio.to_thread(verify_guided_output, destination, int(job["output_frame_count"]))
        return result

    async def watermark_reference_output(self, job: dict[str, Any], output: dict[str, str]) -> dict[str, str]:
        source = _safe_local_path(COMFY_OUTPUT_ROOT, output.get("subfolder"), output["filename"])
        destination = source.with_name(f"{source.stem}.watermarked.mp4")
        # ComfyUI history still points at the raw file after a worker restart.
        # GIF conversion also removes its MP4, so recognize either finished asset.
        completed = destination.with_suffix(".gif") if job.get("output_format") == "gif" else destination
        if job.get("original_audio_reference") is not None:
            completed = destination.with_name(f"{destination.stem}.original-audio.mp4")
        if not (completed.is_file() and completed.stat().st_size):
            if not (destination.is_file() and destination.stat().st_size):
                await self.update_progress(str(job["id"]), 97)
                await asyncio.to_thread(watermark_generated_video, source, destination)
        source.unlink(missing_ok=True)
        return {**output, "filename": destination.name}

    async def convert_gif_output(self, job: dict[str, Any], output: dict) -> dict:

        source_path = _safe_local_path(
            COMFY_OUTPUT_ROOT, output.get("subfolder"), output["filename"]
        )
        gif_path = source_path.with_suffix(".gif")
        if not gif_path.is_file() or gif_path.stat().st_size == 0:
            if not source_path.is_file():
                raise RuntimeError("The generated video is unavailable for GIF conversion")
            await self.update_progress(str(job["id"]), 97)
            gif_executable, gif_message = _gif_conversion_status()
            if not gif_executable:
                raise RuntimeError(gif_message)

            temporary_gif_path = gif_path.with_name(f"{gif_path.stem}.part.gif")
            temporary_gif_path.unlink(missing_ok=True)
            process = await asyncio.to_thread(
                subprocess.run,
                [
                    gif_executable,
                    "-y",
                    "-i",
                    str(source_path),
                    "-filter_complex",
                    "fps=12,split[frames][palette_input];[palette_input]palettegen=max_colors=192[palette];[frames][palette]paletteuse=dither=sierra2_4a",
                    "-loop",
                    "0",
                    str(temporary_gif_path),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=False,
            )
            if process.returncode != 0 or not temporary_gif_path.is_file() or temporary_gif_path.stat().st_size == 0:
                temporary_gif_path.unlink(missing_ok=True)
                detail = process.stderr.decode("utf-8", errors="replace")[-800:]
                raise RuntimeError(f"GIF conversion failed: {detail}")
            temporary_gif_path.replace(gif_path)
        source_path.unlink(missing_ok=True)

        return {
            "filename": gif_path.name,
            "subfolder": output.get("subfolder") or "",
            "type": output.get("type") or "output",
        }

    async def submit_prompt(
        self, job_id: str, workflow: dict[str, Any], first_name: str | None, last_name: str | None
    ) -> tuple[str, str]:
        assert self.http is not None
        client_id = str(uuid.uuid4())
        async with self.pool.connection() as conn:
            await conn.execute("UPDATE video_generation_queue SET comfy_client_id=%s WHERE id=%s AND generation_mode='extend'", (client_id,job_id))
            await conn.commit()
        async with self.http.post(
            f"{COMFY_BASE_URL}/prompt", json={"prompt": workflow, "client_id": client_id, "extra_data": {"mobians_job_id": job_id}}
        ) as response:
            payload = await response.json(content_type=None)
            if response.status != 200 or not payload.get("prompt_id"):
                raise RuntimeError(f"ComfyUI rejected workflow ({response.status}): {payload}")
        prompt_id = str(payload["prompt_id"])
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE video_generation_queue
                    SET comfy_prompt_id = %s, comfy_client_id = %s,
                        first_input_name = %s, last_input_name = %s,
                        first_frame = NULL, last_frame = NULL, progress = 3, updated_at = NOW()
                    WHERE id = %s AND status = 'processing'
                    """,
                    (prompt_id, client_id, first_name, last_name, job_id),
                )
                await cur.execute("UPDATE video_generation_references SET media = NULL WHERE job_id = %s", (job_id,))
            await conn.commit()
        return prompt_id, client_id

    async def _history(self, prompt_id: str) -> dict[str, Any] | None:
        assert self.http is not None
        async with self.http.get(f"{COMFY_BASE_URL}/history/{prompt_id}") as response:
            if response.status == 404:
                return None
            response.raise_for_status()
            payload = await response.json(content_type=None)
        entry = payload.get(prompt_id) if isinstance(payload, dict) else None
        return entry if isinstance(entry, dict) else None

    async def wait_for_prompt(
        self, job_id: str, prompt_id: str, client_id: str | None = None
    ) -> dict[str, Any]:
        assert self.http is not None
        parsed = urlparse(COMFY_BASE_URL)
        scheme = "wss" if parsed.scheme == "https" else "ws"
        ws_url = f"{scheme}://{parsed.netloc}/ws?clientId={client_id or uuid.uuid4()}"
        deadline = asyncio.get_running_loop().time() + GENERATION_TIMEOUT_SECONDS
        progress = 3
        try:
            async with self.http.ws_connect(ws_url, heartbeat=30, receive_timeout=30) as websocket:
                while asyncio.get_running_loop().time() < deadline:
                    history = await self._history(prompt_id)
                    if history:
                        output = _video_output(history)
                        status = history.get("status") or {}
                        if output:
                            return history
                        if status.get("status_str") == "error" or status.get("completed") is False:
                            messages = status.get("messages") or []
                            raise RuntimeError(f"ComfyUI execution failed: {messages[-1] if messages else status}")
                    try:
                        message = await websocket.receive(timeout=15)
                    except asyncio.TimeoutError:
                        continue
                    if message.type != aiohttp.WSMsgType.TEXT:
                        continue
                    event = json.loads(message.data)
                    data = event.get("data") or {}
                    if event.get("type") == "progress" and str(data.get("prompt_id")) == prompt_id:
                        value = int(data.get("value") or 0)
                        maximum = max(1, int(data.get("max") or 1))
                        progress = max(progress, min(96, 5 + int(value / maximum * 90)))
                        await self.update_progress(job_id, progress)
                    if event.get("type") == "execution_error" and str(data.get("prompt_id")) == prompt_id:
                        raise RuntimeError(str(data.get("exception_message") or "ComfyUI execution failed"))
        except aiohttp.WSServerHandshakeError:
            logger.warning("ComfyUI websocket unavailable; falling back to history polling")

        while asyncio.get_running_loop().time() < deadline:
            history = await self._history(prompt_id)
            if history and _video_output(history):
                return history
            await asyncio.sleep(5)
        raise RuntimeError("Video generation timed out")

    async def update_progress(self, job_id: str, progress: int) -> None:
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE video_generation_queue
                    SET progress = GREATEST(progress, %s), worker_heartbeat_at = NOW(), updated_at = NOW()
                    WHERE id = %s AND status = 'processing'
                    """,
                    (progress, job_id),
                )
            await conn.commit()

    async def complete_job(self, job_id: str, output: dict[str, str]) -> None:
        mime = mimetypes.guess_type(output["filename"])[0] or "video/mp4"
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE video_generation_queue
                    SET status = 'completed', progress = 100, completed_at = NOW(),
                        expires_at = NOW() + INTERVAL '24 hours', output_filename = %s,
                        output_subfolder = %s, output_type = %s, output_mime = %s,
                        first_frame = NULL, last_frame = NULL, original_audio = NULL, error_message = NULL, updated_at = NOW(),
                        output_frame_count = COALESCE(%s,output_frame_count),
                        output_has_audio = COALESCE(%s,output_has_audio)
                    WHERE id = %s AND status = 'processing'
                    """,
                    (output["filename"], output["subfolder"], output["type"], mime, output.get("frame_count"), output.get("has_audio"), job_id),
                )
                await cur.execute("UPDATE video_generation_references SET media = NULL WHERE job_id = %s", (job_id,))
            await conn.commit()
        logger.info("Video job %s completed: %s", job_id, output["filename"])
        try:
            await asyncio.to_thread(self.cleanup_audio_guidance, job_id)
        except (OSError, ValueError) as exc:
            logger.warning("Audio guidance cleanup deferred for %s: %s", job_id, exc)
        if output.get("frame_count") is not None:
            try:
                await asyncio.to_thread(self.cleanup_extension_files, job_id)
            except OSError as exc:
                logger.warning("Extension scratch cleanup deferred for %s: %s", job_id, exc)

    async def fail_job(self, job_id: str | None, error: str) -> None:
        if not job_id:
            return
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE video_generation_queue
                    SET status = 'failed', completed_at = NOW(), expires_at = NOW() + INTERVAL '24 hours',
                        first_frame = NULL, last_frame = NULL, original_audio = NULL, error_message = %s, updated_at = NOW()
                    WHERE id = %s AND status IN ('pending', 'processing')
                    """,
                    (error[:1000], job_id),
                )
                if cur.rowcount:
                    await cur.execute(
                        "SELECT * FROM safe_refund_video_credits(%s, %s)",
                        (job_id, f"Video generation failed: {error[:400]}"),
                    )
                    await cur.execute("UPDATE video_generation_references SET media = NULL WHERE job_id = %s", (job_id,))
                    await cur.execute("UPDATE video_generation_extensions SET source_media=NULL WHERE job_id=%s", (job_id,))
            await conn.commit()

    async def _comfy_queue_prompt_ids(self) -> set[str]:
        assert self.http is not None
        async with self.http.get(f"{COMFY_BASE_URL}/queue") as response:
            response.raise_for_status()
            payload = await response.json(content_type=None)
        ids: set[str] = set()
        for key in ("queue_running", "queue_pending"):
            for entry in payload.get(key) or []:
                if isinstance(entry, list) and len(entry) > 1:
                    ids.add(str(entry[1]))
        return ids

    async def recover_extension_submission(self, job: dict) -> tuple[str | None, dict | None]:
        """Find an accepted prompt after its HTTP acknowledgement was lost."""
        assert self.http is not None
        job_id = str(job["id"])
        folder = self._extension_output_folder(job_id)
        for filename in (["complete.gif", "complete.mp4"] if job.get("output_format") == "gif" else ["complete.mp4"]):
            if (folder / filename).is_file():
                return None, dict(filename=filename,subfolder=folder.relative_to(COMFY_OUTPUT_ROOT).as_posix(),type="output")
        def matches(entry: Any) -> bool:
            if not isinstance(entry, list) or len(entry) < 4:
                return False
            extra = entry[3] if isinstance(entry[3], dict) else {}
            return extra.get("mobians_job_id") == job_id or (job.get("comfy_client_id") and extra.get("client_id") == job["comfy_client_id"])
        async with self.http.get(f"{COMFY_BASE_URL}/queue") as response:
            response.raise_for_status()
            queue = await response.json()
        for key in ("queue_running", "queue_pending"):
            for entry in queue.get(key, []):
                if matches(entry):
                    return str(entry[1]), None
        async with self.http.get(f"{COMFY_BASE_URL}/history", params={"max_items": 200}) as response:
            response.raise_for_status()
            histories = await response.json()
        for prompt_id, history in histories.items():
            if matches(history.get("prompt")):
                return str(prompt_id), _video_output(history)
        # A ComfyUI restart can clear history after it has saved the output.
        extension = await self.extension_inputs(job_id)
        for path in sorted(folder.glob("raw*.mp4"), reverse=True) if folder.exists() else []:
            try:
                info = await asyncio.to_thread(probe_extension_media, path, validate_source=False)
                if info.frames == extension["context_frame_count"] + extension["added_frame_count"]:
                    return None, dict(filename=path.name,subfolder=folder.relative_to(COMFY_OUTPUT_ROOT).as_posix(),type="output")
            except (OSError, ValueError):
                continue
        return None, None

    async def reconcile_processing_jobs(self, *, skip_health_check: bool = False) -> None:
        if not skip_health_check:
            healthy, message = await self.comfy_health()
            if not healthy:
                logger.warning("Processing-job reconciliation deferred: %s", message)
                return
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    "SELECT * FROM video_generation_queue WHERE status = 'processing' ORDER BY started_at"
                )
                jobs = [dict(row) for row in await cur.fetchall()]
        queued_ids = await self._comfy_queue_prompt_ids()
        for job in jobs:
            job_id = str(job["id"])
            self.current_job_id = job_id
            try:
                prompt_id = str(job.get("comfy_prompt_id") or "")
                if job.get("generation_mode") == "extend" and not prompt_id and job.get("comfy_client_id"):
                    recovered_id, output = await self.recover_extension_submission(job)
                    if recovered_id:
                        prompt_id = recovered_id
                        queued_ids.add(prompt_id)
                        async with self.pool.connection() as conn:
                            await conn.execute("UPDATE video_generation_queue SET comfy_prompt_id=%s WHERE id=%s AND status='processing'", (prompt_id,job_id))
                            await conn.commit()
                    if output:
                        await self.complete_job(job_id, await self.prepare_output(job, output))
                        continue
                    if not prompt_id:
                        started = job.get("started_at") or _utcnow()
                        if (_utcnow()-started).total_seconds() < 120:
                            await self._publish_heartbeat("processing", "Recovering extension submission")
                            continue
                        await self.fail_job(job_id, "The interrupted extension submission could not be confirmed")
                        continue
                if prompt_id:
                    history = await self._history(prompt_id)
                    output = _video_output(history) if history else None
                    if output:
                        await self.complete_job(job_id, await self.prepare_output(job, output))
                        continue
                    if job.get("generation_mode") == "extend" and prompt_id not in queued_ids:
                        _, saved_output = await self.recover_extension_submission(job)
                        if saved_output:
                            await self.complete_job(job_id, await self.prepare_output(job, saved_output))
                            continue
                    if prompt_id in queued_ids:
                        history = await self.wait_for_prompt(job_id, prompt_id, job.get("comfy_client_id"))
                        output = _video_output(history)
                        if output:
                            await self.complete_job(job_id, await self.prepare_output(job, output))
                            continue
                    await self.fail_job(job_id, "Interrupted job could not be found in ComfyUI queue or history")
                    continue
                recoverable = bool(job.get("first_frame"))
                if job.get("generation_mode") == "ref2v":
                    recoverable = any(ref.get("media") for ref in await self.reference_inputs(job_id))
                elif job.get("generation_mode") == "extend":
                    extension = await self.extension_inputs(job_id)
                    recoverable = bool(extension.get("source_media") or extension.get("source_job_id") or extension.get("source_input_name"))
                if recoverable:
                    async with self.pool.connection() as conn:
                        await conn.execute("UPDATE video_generation_queue SET status='pending',started_at=NULL,progress=0,updated_at=NOW() WHERE id=%s AND status='processing'", (job_id,))
                        await conn.commit()
                else:
                    await self.fail_job(job_id, "Interrupted job has no recoverable input data")
            except (aiohttp.ClientError, asyncio.TimeoutError):
                raise
            except Exception as exc:
                await self.fail_job(job_id, f"Could not recover interrupted job: {exc}")
            finally:
                self.current_job_id = None

    async def cleanup_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                await asyncio.wait_for(self.stop_event.wait(), timeout=600)
            except asyncio.TimeoutError:
                await self.cleanup_expired_files()

    async def cleanup_expired_files(self) -> None:
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """
                    SELECT * FROM video_generation_queue
                    WHERE (status = 'completed' AND expires_at <= NOW())
                       OR (status IN ('failed', 'cancelled', 'expired') AND updated_at <= NOW() - INTERVAL '24 hours')
                    FOR UPDATE SKIP LOCKED
                    """
                )
                jobs = [dict(row) for row in await cur.fetchall()]
                for job in jobs:
                    try:
                        await asyncio.to_thread(self.cleanup_audio_guidance, str(job["id"]))
                        # The selection above locks the source row; use a fresh
                        # statement to see children committed while it was being
                        # selected. This closes the booking/expiration race.
                        await cur.execute("""SELECT EXISTS (
                            SELECT 1 FROM video_generation_extensions e JOIN video_generation_queue child ON child.id=e.job_id
                            WHERE e.source_job_id=%s AND child.status IN ('pending','processing')) AS in_use""", (job["id"],))
                        if (await cur.fetchone())["in_use"]:
                            continue
                        if job.get("generation_mode") == "extend":
                            await asyncio.to_thread(self.cleanup_extension_files, str(job["id"]), expired=True)
                        elif job.get("output_filename"):
                            output = _safe_local_path(
                                COMFY_OUTPUT_ROOT, job.get("output_subfolder"), str(job["output_filename"])
                            )
                            output.unlink(missing_ok=True)
                        await cur.execute("SELECT input_name FROM video_generation_references WHERE job_id = %s", (job["id"],))
                        reference_names = [row["input_name"] for row in await cur.fetchall()]
                        for input_name in (job.get("first_input_name"), job.get("last_input_name"), *reference_names):
                            if input_name:
                                input_path = _safe_local_path(COMFY_INPUT_ROOT, None, str(input_name))
                                input_path.unlink(missing_ok=True)
                        await cur.execute("DELETE FROM video_generation_references WHERE job_id = %s", (job["id"],))
                        await cur.execute("UPDATE video_generation_extensions SET source_media=NULL,source_input_name=NULL WHERE job_id=%s", (job["id"],))
                        await cur.execute(
                            """
                            UPDATE video_generation_queue
                            SET status = 'expired', first_frame = NULL, last_frame = NULL, original_audio = NULL,
                                first_frame_thumbnail = NULL, last_frame_thumbnail = NULL,
                                output_filename = NULL, output_subfolder = NULL, updated_at = NOW()
                            WHERE id = %s
                            """,
                            (job["id"],),
                        )
                    except (OSError, ValueError) as exc:
                        logger.error("Cleanup failed for video job %s: %s", job["id"], exc)
            await conn.commit()


async def main() -> None:
    worker = VideoWorker()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError):
            loop.add_signal_handler(sig, worker.request_stop)
    await worker.start()


async def health_check() -> None:
    worker = VideoWorker()
    worker.http = aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=60, connect=10), trust_env=True
    )
    try:
        storage_ok, storage_message = worker._storage_status()
        comfy_ok, comfy_message = await worker.comfy_health(force=True)
        logger.info("Storage: %s", storage_message)
        logger.info("ComfyUI: %s", comfy_message)
        if not storage_ok or not comfy_ok:
            raise SystemExit(1)
    finally:
        await worker.http.close()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    asyncio.run(health_check() if "--health-check" in sys.argv else main())
