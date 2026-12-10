import base64
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import BackgroundTasks
from PIL import Image

import backend


class KleinWatermarkTests(unittest.IsolatedAsyncioTestCase):
    async def test_completed_edit_endpoints_watermark_manual_upload_result(self):
        image = Image.new('RGB', (256, 256), (65, 140, 210))
        image_bytes = io.BytesIO()
        image.save(image_bytes, format='PNG')
        finished_image = base64.b64encode(image_bytes.getvalue()).decode('ascii')
        provenance = {'instruction': 'Change the shirt color.', 'model': 'FLUX.2-klein-4B'}
        job = {
            'status': 'completed', 'queue_position': None, 'error_message': None,
            'finished_images': '{' + finished_image + '}', 'prompt': provenance['instruction'],
            'prompt_template': None, 'negative_prompt': '', 'seed': 123, 'guidance_scale': 1,
            'job_type': 'instruction_edit', 'model': 'FLUX.2-klein-4B', 'loras': [],
            'lossy_images': False, 'user_id': 'test-user', 'credit_cost': 0,
            'refunded': False, 'control_image': None, 'edit_provenance': provenance,
        }
        owner = {'user_id': 'test-user'}

        with patch.object(backend, 'get_generation_job_details', AsyncMock(return_value=job)):
            result = await backend.get_job(SimpleNamespace(job_id='test-job'), BackgroundTasks(), owner)
            image_response = await backend.get_job_image('test-job', 0, owner)

        output_bytes = base64.b64decode(json.loads(result.body)['result'][0])
        self.assertEqual(output_bytes, image_response.body)
        with Image.open(io.BytesIO(output_bytes)) as output:
            self.assertNotEqual(output.convert('RGB').tobytes(), image.tobytes())
            self.assertEqual(output.convert('RGB').getpixel((255, 255)), image.getpixel((255, 255)))
            self.assertEqual(json.loads(output.info['edit_provenance']), provenance)


if __name__ == '__main__':
    unittest.main()
