import unittest
from unittest.mock import AsyncMock, patch

import backend


CUSTOM_MODEL_SETTINGS = [
    {
        "model_id": "customModel",
        "display_name": "Custom Model",
        "base_model": "CustomBase",
        "default_cfg": 6,
        "credit_cost": 18,
        "lora_credit_cost": 4,
        "supports_sdxl_resolution": False,
        "supports_regional_prompting": True,
        "supports_upscale": False,
        "is_active": True,
        "is_default": True,
        "display_order": 1,
    },
    {
        "model_id": "inactiveModel",
        "display_name": "Inactive Model",
        "base_model": "InactiveBase",
        "default_cfg": 7,
        "credit_cost": 99,
        "lora_credit_cost": 9,
        "supports_sdxl_resolution": False,
        "supports_regional_prompting": False,
        "supports_upscale": True,
        "is_active": False,
        "is_default": False,
        "display_order": 2,
    },
]


class GenerationModelSettingsTests(unittest.IsolatedAsyncioTestCase):
    def test_generation_model_row_rejects_cfg_outside_slider_range(self):
        row_data = {
            "model_id": "badModel",
            "display_name": "Bad Model",
            "base_model": "CustomBase",
            "default_cfg": 0,
            "credit_cost": 1,
            "lora_credit_cost": 0,
            "supports_sdxl_resolution": False,
            "supports_regional_prompting": False,
            "supports_upscale": True,
            "is_active": True,
            "is_default": False,
            "display_order": 1,
        }

        with self.assertRaisesRegex(ValueError, "Invalid default_cfg"):
            backend._generation_model_from_row(
                tuple(row_data[column] for column in backend.GENERATION_MODEL_COLUMNS)
            )

    def test_generation_model_row_rejects_decimal_cfg(self):
        row_data = {
            "model_id": "badModel",
            "display_name": "Bad Model",
            "base_model": "CustomBase",
            "default_cfg": 6.5,
            "credit_cost": 1,
            "lora_credit_cost": 0,
            "supports_sdxl_resolution": False,
            "supports_regional_prompting": False,
            "supports_upscale": True,
            "is_active": True,
            "is_default": False,
            "display_order": 1,
        }

        with self.assertRaisesRegex(ValueError, "Invalid default_cfg"):
            backend._generation_model_from_row(
                tuple(row_data[column] for column in backend.GENERATION_MODEL_COLUMNS)
            )

    def test_normalize_model_id_uses_active_db_default(self):
        normalized = backend.normalize_model_id("missingModel", CUSTOM_MODEL_SETTINGS)

        self.assertEqual(normalized, "customModel")

    def test_normalize_model_id_ignores_inactive_models(self):
        normalized = backend.normalize_model_id("inactiveModel", CUSTOM_MODEL_SETTINGS)

        self.assertEqual(normalized, "customModel")

    async def test_get_credit_cost_uses_loaded_model_settings(self):
        with patch.object(backend, "get_generation_models", AsyncMock(return_value=CUSTOM_MODEL_SETTINGS)):
            cost = await backend.get_credit_cost("customModel", [{}, {}])

        self.assertEqual(cost, 26)

    async def test_get_upscale_credit_cost_uses_loaded_model_settings(self):
        with patch.object(backend, "get_generation_models", AsyncMock(return_value=CUSTOM_MODEL_SETTINGS)):
            cost = await backend.get_upscale_credit_cost("customModel", [{}])

        self.assertEqual(cost, 66)

    async def test_supported_lora_base_models_come_from_active_models(self):
        with patch.object(backend, "get_generation_models", AsyncMock(return_value=CUSTOM_MODEL_SETTINGS)):
            supported = await backend.get_supported_lora_base_models()

        self.assertEqual(supported, {"CustomBase"})


if __name__ == "__main__":
    unittest.main()
