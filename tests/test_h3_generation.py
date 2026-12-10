"""MiniMax H3 Image as a generation model (h3_generation.py): what a job may carry and what is fixed for it."""
import asyncio
import contextlib
import unittest
from types import SimpleNamespace

from fastapi import HTTPException

import h3_generation
import image_edit
import regional_payload


def job(**changes):
    values = dict(model=h3_generation.MODEL_ID, job_type='txt2img', prompt='a fox in a city at night', negative_prompt='blurry',
                  width=512, height=768, seed=7, batch_size=4, steps=20, guidance_scale=7, strength=0.7, loras=[],
                  image=None, mask_image=None, control_image=None, color_inpaint=None, enable_upscale=False)
    values.update(changes)
    return SimpleNamespace(**values)


class H3Generation(unittest.TestCase):
    def test_it_is_not_one_of_the_editing_models(self):
        self.assertNotIn(h3_generation.MODEL_ID, image_edit.IMAGE_EDIT_MODEL_IDS)
        self.assertNotEqual(h3_generation.MODEL_ID, image_edit.H3_MODEL_ID)

    def test_the_catalog_offers_text_to_image_only_with_fixed_settings(self):
        offered = h3_generation.capabilities()
        self.assertEqual(offered['supported_operations'], ['txt2img'])
        self.assertEqual((offered['output_count'], offered['default_steps'], offered['fixed_cfg']), (4, 6, 1))
        for flag in ('supports_negative_prompt', 'supports_upscale'):
            self.assertIs(offered[flag], False, flag)
        for flag in ('supports_loras', 'supports_regional_prompting'):
            self.assertIs(offered[flag], True, flag)
        self.assertEqual(offered['max_loras'], 3)
        self.assertIs(offered['supports_dynamic_prompting'], True)      # Prompt Ideas: expanded by the API, not the worker

    def test_a_job_gets_the_models_own_settings_and_a_text_to_image_size(self):
        for sent, generated in (((512, 512), (1024, 1024)), ((512, 768), (832, 1248)), ((768, 512), (1248, 832)),
                                ((1248, 832), (1248, 832))):
            with self.subTest(sent=sent):
                request = job(width=sent[0], height=sent[1])
                h3_generation.validate_request(request)
                self.assertEqual((request.width, request.height), generated)
                self.assertEqual((request.steps, request.guidance_scale, request.negative_prompt, request.batch_size), (6, 1, '', 4))
                self.assertEqual(request.width % 32 + request.height % 32, 0)       # the worker's own rule
                h3_generation.validate_request(request)                             # the API checks a job twice
                self.assertEqual((request.width, request.height), generated)

    def test_what_the_model_cannot_do_is_refused_before_a_charge(self):
        for label, changes in (('an image to change', dict(job_type='img2img', image='data:image/png;base64,AAAA')),
                               ('a picture beside a text job', dict(image='data:image/png;base64,AAAA')),
                               ('inpainting', dict(job_type='inpainting', mask_image='x')),
                               ('upscale job', dict(job_type='txt2img_upscale')),
                               ('an edit', dict(job_type='instruction_edit')),
                               ('more LoRAs than three', dict(loras=[dict(id=number, strength=1) for number in range(4)])),
                               ('another number of pictures', dict(batch_size=1)),
                               ('a size of its own', dict(width=2048, height=2048)),
                               ('no prompt', dict(prompt='   ')),
                               ('a prompt too long', dict(prompt='a' * 4001)),
                               ('a bad seed', dict(seed=-1))):
            with self.subTest(label), self.assertRaises(HTTPException) as refused:
                h3_generation.validate_request(job(**changes))
            self.assertEqual(refused.exception.status_code, 400, label)

    def test_loras_and_regions_pass_the_models_rules(self):
        regions = dict(enabled=True, version=2, regions=[dict(prompt='a fox', x=0, y=0, width=.5, height=1)])
        request = job(loras=[dict(id=1, strength=.8)], control_image='__regional_prompting__:{}', regional_prompting=regions)
        h3_generation.validate_request(request)
        self.assertEqual(len(request.loras), 1)
        self.assertIs(request.regional_prompting, regions)      # checked by the shared rules, left alone here
        self.assertIsNone(request.control_image)


class Catalog:
    """Stands in for the database: lora_metadata rows by id."""
    def __init__(self, rows):
        self.rows, self.asked = rows, []

    @contextlib.asynccontextmanager
    async def connection(self, label):
        catalog = self

        class Cursor:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *error):
                return False

            async def execute(self, sql, values):
                catalog.asked.append(values)
                self.row = next((row for row in catalog.rows if values[0] in (None, row[0]) and values[2] in (None, row[1])), None)

            async def fetchone(self):
                return self.row

        yield SimpleNamespace(cursor=Cursor)


class Loras(unittest.TestCase):
    ROWS = [(11, 9011, 'Fantasy style', 'v1', 'MiniMax H3 Image', 'D:/mobians_api/loras/MiniMax H3 Image/a/a.safetensors'),
            (12, 9012, 'Krea thing', 'v1', 'Krea 2', 'D:/mobians_api/loras/Krea 2/b/b.safetensors'),
            (13, 9013, 'Not downloaded', 'v1', 'MiniMax H3 Image', None)]

    def hydrate(self, loras):
        return asyncio.run(h3_generation.hydrate_loras(loras, Catalog(self.ROWS).connection))

    def test_a_choice_is_rebuilt_from_the_catalog_row(self):
        chosen = self.hydrate([dict(version_id=9011, strength='0.6', file_path='/etc/passwd', base_model='anything', is_minor=False)])
        self.assertEqual(chosen, [dict(id=11, version_id=9011, name='Fantasy style', version='v1', base_model='MiniMax H3 Image',
                                       file_path='D:/mobians_api/loras/MiniMax H3 Image/a/a.safetensors', strength=0.6)])
        self.assertEqual(self.hydrate([]), [])
        self.assertEqual(self.hydrate(None), [])

    def test_other_models_loras_missing_files_repeats_and_bad_strengths_are_refused(self):
        for label, loras in (('another model', [dict(id=12)]), ('no file yet', [dict(id=13)]), ('unknown', [dict(id=99)]),
                             ('twice', [dict(id=11), dict(version_id=9011)]), ('too strong', [dict(id=11, strength=2.5)]),
                             ('not a number', [dict(id=11, strength='much')]), ('no id', [dict(strength=1)]),
                             ('four', [dict(id=11)] * 4), ('not a list', 'x')):
            with self.subTest(label), self.assertRaises(HTTPException) as refused:
                self.hydrate(loras)
            self.assertEqual(refused.exception.status_code, 400, label)


class MinorLoraPrefix(unittest.TestCase):
    PREFIX = 'Wholesome, fully clothed, non-sexual scene. '

    def test_every_prompt_gets_the_sentence_once_where_it_fits(self):
        regions = dict(enabled=True, regions=[dict(prompt='a fox', inherit_base_prompt=True), dict(prompt='a wolf', inherit_base_prompt=False),
                                              dict(prompt='x' * 3990)])
        request = job(prompt='two friends', regional_prompting=regions)
        for _ in range(2):      # the API runs its checks twice on a job
            h3_generation.add_minor_prefix(request, self.PREFIX, max_region=4000)
        self.assertEqual(request.prompt, self.PREFIX + 'two friends')
        self.assertEqual([region['prompt'][:20] for region in regions['regions']],
                         [(self.PREFIX + 'a fox')[:20], (self.PREFIX + 'a wolf')[:20], 'x' * 20])
        full = job(prompt='y' * 3990)
        h3_generation.add_minor_prefix(full, self.PREFIX, max_region=4000)
        self.assertEqual(full.prompt, 'y' * 3990)


class Regions(unittest.TestCase):
    """The shared regional rules know the model as its own family."""
    MODEL = dict(model_id=h3_generation.MODEL_ID, base_model=h3_generation.LORA_BASE_MODEL, **h3_generation.capabilities())

    def test_the_catalog_offers_regions_for_text_to_image_without_negatives_or_region_loras(self):
        self.assertEqual(regional_payload.regional_family(self.MODEL), 'h3')
        offered = regional_payload.regional_capabilities(self.MODEL)
        self.assertEqual((offered['supported'], offered['job_types'], offered['max_regions']), (True, ['txt2img'], 8))
        self.assertEqual((offered['negative_prompts'], offered['layout_hints'], offered['region_loras'], offered['max_total_loras']),
                         (False, True, False, 3))

    def test_the_other_families_are_as_before(self):
        for base, family, negatives, hints in (('Krea 2', 'krea', False, True), ('Illustrious', 'sdxl', True, False),
                                               ('Anima', 'anima', True, False)):
            model = dict(base_model=base, supports_regional_prompting=True)
            self.assertEqual(regional_payload.regional_family(model), family)
            offered = regional_payload.regional_capabilities(model)
            self.assertEqual((offered['negative_prompts'], offered['layout_hints']), (negatives, hints), base)


if __name__ == '__main__':
    unittest.main()
