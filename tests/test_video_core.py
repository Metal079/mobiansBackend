import io
import unittest

from PIL import Image, PngImagePlugin

from video_core import (
    VIDEO_MAX_FRAME_BYTES,
    VideoInputError,
    build_minimax_h3_workflow,
    effective_service_state,
    normalize_video_frame,
    price_for_duration,
    video_frame_needs_watermark,
    watermark_video_frame,
    normalize_prompt,
)


class VideoCoreTests(unittest.TestCase):
    def make_png(self, size=(900, 600), mode="RGB"):
        image = Image.new(mode, size, color=(25, 90, 180))
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("private", "this should be stripped")
        output = io.BytesIO()
        image.save(output, format="PNG", pnginfo=metadata)
        return output.getvalue()

    def test_server_authoritative_duration_prices(self):
        self.assertEqual(
            [price_for_duration(seconds) for seconds in range(5, 21)],
            [70, 110, 140, 160, 190, 210, 240, 270, 290, 320, 350, 410, 420, 470, 490, 520],
        )
        self.assertEqual(price_for_duration(15), price_for_duration(5) * 5)
        for invalid in (4, 21, 5.5, 20.5, True, "six"):
            with self.assertRaises(VideoInputError):
                price_for_duration(invalid)

    def test_visual_prompt_reserves_space_for_an_appended_camera_command(self):
        accepted_prompt = "a" * 8_020

        self.assertEqual(normalize_prompt(accepted_prompt), (accepted_prompt, None))
        with self.assertRaisesRegex(VideoInputError, "8020 characters or fewer"):
            normalize_prompt(accepted_prompt + "a")

    def test_audio_direction_accepts_4000_characters_and_rejects_more(self):
        accepted_audio = "a" * 4_000

        self.assertEqual(normalize_prompt("Animate the scene", accepted_audio), ("Animate the scene", accepted_audio))
        with self.assertRaisesRegex(VideoInputError, "4000 characters or fewer"):
            normalize_prompt("Animate the scene", accepted_audio + "a")

    def test_frame_normalization_strips_metadata_and_builds_small_thumbnail(self):
        normalized = normalize_video_frame(self.make_png())

        self.assertEqual(normalized.mime_type, "image/png")
        self.assertEqual(normalized.thumbnail_mime_type, "image/webp")
        self.assertEqual((normalized.width, normalized.height), (900, 600))
        with Image.open(io.BytesIO(normalized.image_bytes)) as image:
            self.assertEqual(image.mode, "RGB")
            self.assertNotIn("private", image.info)
        with Image.open(io.BytesIO(normalized.thumbnail_bytes)) as thumbnail:
            self.assertLessEqual(max(thumbnail.size), 384)

    def test_frame_validation_rejects_invalid_and_oversized_inputs(self):
        with self.assertRaises(VideoInputError):
            normalize_video_frame(b"not an image")
        with self.assertRaises(VideoInputError):
            normalize_video_frame(b"x" * (VIDEO_MAX_FRAME_BYTES + 1))

    def test_external_video_frames_receive_mobians_watermark(self):
        original = normalize_video_frame(self.make_png())
        watermarked = watermark_video_frame(original)

        self.assertEqual((watermarked.width, watermarked.height), (original.width, original.height))
        self.assertNotEqual(watermarked.image_bytes, original.image_bytes)
        with Image.open(io.BytesIO(watermarked.image_bytes)) as image:
            colors = image.crop((0, 0, image.width // 2, image.height // 4)).getcolors(maxcolors=1_000_000)
            self.assertIsNotNone(colors)
            self.assertGreater(len(colors or []), 1)

    def test_only_direct_upload_sources_require_watermark(self):
        self.assertTrue(video_frame_needs_watermark("upload"))
        self.assertTrue(video_frame_needs_watermark(None))
        self.assertFalse(video_frame_needs_watermark("history"))
        with self.assertRaises(VideoInputError):
            video_frame_needs_watermark("external")

    def test_first_frame_workflow_removes_last_frame_and_patches_inputs(self):
        workflow = build_minimax_h3_workflow(
            first_input_name="mobians_video/first.png",
            last_input_name=None,
            prompt="A gentle camera orbit",
            audio_prompt="wind through leaves",
            duration_seconds=5,
            aspect_ratio="landscape",
            seed=123,
            job_id="abc-123",
        )

        self.assertEqual(workflow["162"]["inputs"]["image"], "mobians_video/first.png")
        self.assertNotIn("163", workflow)
        self.assertNotIn("last_frame", workflow["164"]["inputs"])
        self.assertIn("119", workflow)
        self.assertIn("120", workflow)
        self.assertEqual(workflow["132"]["inputs"]["value"], 5)
        self.assertEqual(workflow["129"]["inputs"]["noise_seed"], 123)
        self.assertEqual((workflow["164"]["inputs"]["width"], workflow["164"]["inputs"]["height"]), (768, 512))
        self.assertEqual(workflow["124"]["inputs"]["steps"], 8)
        self.assertEqual(workflow["130"]["inputs"]["fps"], 24)
        self.assertEqual(workflow["123"]["inputs"]["sampler_name"], "euler")
        self.assertIn("Audio: wind through leaves", workflow["164"]["inputs"]["prompt"])
        self.assertEqual(workflow["92"]["inputs"]["filename_prefix"], "video/MiniMax_H3/abc-123")

    def test_workflow_uses_exact_website_dimensions_without_selector_rounding(self) -> None:
        expected = {
            "square": (640, 640),
            "landscape": (768, 512),
            "portrait": (512, 768),
        }
        for aspect_ratio, comfy_value in expected.items():
            with self.subTest(aspect_ratio=aspect_ratio):
                workflow = build_minimax_h3_workflow(
                    job_id=f"job-{aspect_ratio}",
                    prompt="Animate the frame",
                    audio_prompt=None,
                    duration_seconds=5,
                    aspect_ratio=aspect_ratio,
                    seed=123,
                    first_input_name="first.png",
                    last_input_name=None,
                )
                self.assertEqual((workflow["164"]["inputs"]["width"], workflow["164"]["inputs"]["height"]), comfy_value)
                self.assertNotIn("115", workflow)

    def test_default_turbo_profile_uses_eight_steps_and_native_loader_compatible_weights(self):
        for mode in ('fl2v', 'ref2v'):
            with self.subTest(mode=mode):
                workflow = build_minimax_h3_workflow(
                    generation_mode=mode, first_input_name='first.png' if mode == 'fl2v' else None,
                    reference_images=['reference.png'] if mode == 'ref2v' else None,
                    prompt='A walking character', audio_prompt=None, duration_seconds=5,
                    aspect_ratio='portrait', seed=1, job_id='quality-regression',
                )
                self.assertEqual(workflow['124']['inputs']['steps'], 8)
                self.assertEqual(workflow['124']['inputs']['scheduler'], 'beta')
                self.assertEqual(workflow['123']['inputs']['sampler_name'], 'euler')
                self.assertEqual(workflow['143']['inputs']['lora_name'],
                                 'minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors')
                self.assertEqual(workflow['143']['inputs']['strength_model'], 1)

    def test_first_to_last_workflow_connects_optional_last_frame(self):
        workflow = build_minimax_h3_workflow(
            first_input_name="first.png",
            last_input_name="last.png",
            prompt="Transition between poses",
            audio_prompt=None,
            duration_seconds=10,
            aspect_ratio="portrait",
            seed=987,
            job_id="transition",
        )

        self.assertEqual(workflow["163"]["inputs"]["image"], "last.png")
        self.assertEqual(workflow["164"]["inputs"]["last_frame"], ["163", 0])

    def test_silent_workflow_omits_audio_decode_and_muxing(self):
        workflow = build_minimax_h3_workflow(
            first_input_name="first.png",
            last_input_name=None,
            prompt="A quiet scene",
            audio_prompt="Loud music",
            duration_seconds=5,
            aspect_ratio="square",
            seed=321,
            job_id="silent",
            disable_sound=True,
        )

        self.assertEqual(workflow["164"]["inputs"]["prompt"], "A quiet scene")
        self.assertNotIn("audio", workflow["130"]["inputs"])
        self.assertNotIn("121", workflow)
        self.assertNotIn("120", workflow)

    def test_reference_workflow_removes_all_example_media_and_inactive_branch(self):
        workflow = build_minimax_h3_workflow(
            generation_mode="ref2v", reference_images=["one.png", "two.png"],
            reference_videos=[{"name": "motion.mp4", "use_audio": False}, {"name": "sound.mp4", "use_audio": True}],
            prompt="<Picture 1> follows <Video 1>", audio_prompt=None,
            duration_seconds=5, aspect_ratio="square", seed=1, job_id="reference", disable_sound=True,
        )
        self.assertEqual(workflow["125"]["inputs"]["latent_image"], ["136", 1])
        self.assertEqual(workflow["126"]["inputs"]["conditioning"], ["136", 0])
        self.assertNotIn("164", workflow)
        self.assertNotIn("161", workflow)
        self.assertNotIn("audio", workflow["130"]["inputs"])
        self.assertIn("120", workflow)  # Reference audio still conditions a silent output.
        refs = workflow["136"]["inputs"]
        self.assertNotIn("ref_images.ref_image_2", refs)
        self.assertNotIn("ref_video_audios.ref_video_audio_0", refs)
        self.assertEqual(refs["ref_video_audios.ref_video_audio_1"], ["223", 1])
        self.assertEqual(sorted(n["inputs"]["image"] for n in workflow.values() if n["class_type"] == "LoadImage"), ["one.png", "two.png"])
        self.assertEqual((workflow["136"]["inputs"]["width"], workflow["136"]["inputs"]["height"]), (640, 640))

    def test_both_modes_enforce_required_media_and_reject_mixed_modes(self):
        base = dict(prompt="Animate", audio_prompt=None, duration_seconds=5, aspect_ratio="square", seed=1, job_id="bad")
        for media in [dict(), dict(generation_mode="ref2v"), dict(generation_mode="bad", first_input_name="first.png"),
                      dict(first_input_name="first.png", reference_images=["ref.png"]),
                      dict(generation_mode="ref2v", first_input_name="first.png", reference_images=["ref.png"]),
                      dict(generation_mode="ref2v", reference_images=["ref.png"] * 10)]:
            with self.subTest(media=media), self.assertRaises(VideoInputError):
                build_minimax_h3_workflow(**base, **media)

    def test_effective_state_prioritizes_flag_maintenance_heartbeat_and_storage(self):
        self.assertEqual(
            effective_service_state(
                feature_enabled=False,
                desired_state="available",
                worker_status="idle",
                heartbeat_age_seconds=1,
            ),
            "disabled",
        )
        self.assertEqual(
            effective_service_state(
                feature_enabled=True,
                desired_state="maintenance",
                worker_status="idle",
                heartbeat_age_seconds=1,
            ),
            "maintenance",
        )
        self.assertEqual(
            effective_service_state(
                feature_enabled=True,
                desired_state="available",
                worker_status="idle",
                heartbeat_age_seconds=60,
            ),
            "offline",
        )
        self.assertEqual(
            effective_service_state(
                feature_enabled=True,
                desired_state="available",
                worker_status="low_storage",
                heartbeat_age_seconds=1,
            ),
            "low_storage",
        )
        self.assertEqual(
            effective_service_state(
                feature_enabled=True,
                desired_state="available",
                worker_status="processing",
                heartbeat_age_seconds=1,
            ),
            "available",
        )


if __name__ == "__main__":
    unittest.main()
