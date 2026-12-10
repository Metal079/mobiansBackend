import json
import os
import unittest

from fastapi import HTTPException

import backend


class ManualLoraUploadHelperTests(unittest.TestCase):
    def make_safetensors_bytes(self, header):
        header_bytes = json.dumps(header).encode("utf-8")
        return len(header_bytes).to_bytes(8, "little") + header_bytes + b"tensor-data"

    def test_validate_safetensors_header_accepts_valid_header(self):
        header = {"__metadata__": {"format": "pt"}}
        parsed = backend._validate_safetensors_header_bytes(self.make_safetensors_bytes(header))

        self.assertEqual(parsed, header)

    def test_validate_safetensors_header_rejects_truncated_header(self):
        with self.assertRaises(HTTPException) as context:
            backend._validate_safetensors_header_bytes((20).to_bytes(8, "little") + b"{}")

        self.assertEqual(context.exception.status_code, 400)

    def test_build_lora_storage_path_uses_existing_downloader_shape(self):
        original_folder = backend.LORAS_FOLDER
        try:
            backend.LORAS_FOLDER = os.path.join("D:\\mobians_api", "loras")
            path = backend._build_lora_storage_path("Sonic/Manual", "v1:*", "Illustrious")
        finally:
            backend.LORAS_FOLDER = original_folder

        normalized = path.replace("\\", "/")
        self.assertTrue(normalized.endswith("/Illustrious/Sonic_Manual/Sonic_Manual-v1__.safetensors"))

    def test_build_lora_storage_path_can_include_distinct_identity(self):
        original_folder = backend.LORAS_FOLDER
        try:
            backend.LORAS_FOLDER = os.path.join("D:\\mobians_api", "loras")
            path = backend._build_lora_storage_path("Sonic/Manual", "v1:*", "Illustrious", "abc:def")
        finally:
            backend.LORAS_FOLDER = original_folder

        normalized = path.replace("\\", "/")
        self.assertTrue(normalized.endswith("/Illustrious/Sonic_Manual/Sonic_Manual-v1__-abc_def.safetensors"))

    def test_build_manual_lora_download_url_is_non_null_and_stable(self):
        download_url = backend._build_manual_lora_download_url("Sonic/Manual", "v1:*", "Illustrious")

        self.assertEqual(
            download_url,
            "manual-upload://Illustrious/Sonic_Manual/v1__",
        )

    def test_build_manual_lora_download_url_can_include_identity(self):
        download_url = backend._build_manual_lora_download_url("Sonic/Manual", "v1:*", "Illustrious", "abc:def")

        self.assertEqual(
            download_url,
            "manual-upload://Illustrious/Sonic_Manual/v1__/abc_def",
        )

    def test_civitai_version_guard_rejects_manual_ids(self):
        self.assertFalse(backend._has_civitai_version_id(-1))
        self.assertFalse(backend._has_civitai_version_id(None))
        self.assertTrue(backend._has_civitai_version_id(12345))


if __name__ == "__main__":
    unittest.main()
