import base64
import io
import json
import unittest

from PIL import Image

from helper_functions import add_image_metadata, add_watermark, compute_eta_seconds


class HelperFunctionTests(unittest.IsolatedAsyncioTestCase):
    def _metadata(self):
        return {
            "prompt": "a test prompt",
            "negative_prompt": "bad admin token",
            "seed": 123,
            "guidance_scale": 7,
            "job_type": "txt2img",
            "model": "TestModel",
            "loras": [{"name": "LoRA", "version": "v1", "strength": 0.8}],
            "regional_prompting": None,
        }

    async def test_add_image_metadata_accepts_dict_and_lossy_keyword(self):
        image = Image.new("RGB", (64, 64), "blue")

        png_base64 = await add_image_metadata(image, self._metadata(), lossy_image=False)
        webp_base64 = await add_image_metadata(image, self._metadata(), lossy_image=True)

        self.assertTrue(base64.b64decode(png_base64).startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertTrue(base64.b64decode(webp_base64).startswith(b"RIFF"))

    async def test_klein_result_watermarks_uploaded_image_and_preserves_provenance(self):
        image = Image.new('RGB', (64, 64), 'blue')
        provenance = {'instruction': 'Make the shirt blue.', 'model': 'FLUX.2-klein-4B', 'seed': 123}
        metadata = {**self._metadata(), 'model': 'FLUX.2-klein-4B', 'job_type': 'instruction_edit',
                    'loras': None, 'edit_provenance': provenance}
        encoded = await add_image_metadata(image, metadata, lossy_image=False)
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as output:
            self.assertNotEqual(output.convert('RGB').tobytes(), image.tobytes())
            self.assertEqual(output.convert('RGB').getpixel((63, 63)), image.getpixel((63, 63)))
            self.assertEqual(json.loads(output.info['edit_provenance']), provenance)
            self.assertEqual(output.info['loras'], '')

    async def test_klein_result_stamps_even_if_source_already_has_watermark(self):
        source = await add_watermark(Image.new('RGB', (256, 256), 'blue'))
        metadata = {**self._metadata(), 'model': 'FLUX.2-klein-4B', 'job_type': 'instruction_edit'}

        encoded = await add_image_metadata(source.convert('RGB'), metadata)

        with Image.open(io.BytesIO(base64.b64decode(encoded))) as output:
            self.assertNotEqual(output.convert('RGB').tobytes(), source.convert('RGB').tobytes())
            self.assertEqual(output.convert('RGB').getpixel((255, 255)), source.convert('RGB').getpixel((255, 255)))

    def test_compute_eta_seconds_handles_missing_or_zero_rate(self):
        self.assertIsNone(compute_eta_seconds(None, 1.0))
        self.assertIsNone(compute_eta_seconds(5, 0.0))
        self.assertEqual(compute_eta_seconds(5, 2.0), 3)


if __name__ == "__main__":
    unittest.main()
