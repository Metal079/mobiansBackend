"""Which editor the site uses, and what follows from it: the catalog, the price, the queue and the refusals.

The site's editor is the first of image_edit.SITE_EDITORS (MiniMax H3 Image, then Klein) whose row in
generation_models is active. The submit, cost and catalog code runs for real against transaction fixtures; no
database, no GPU, no credits.
"""
import json
import os
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import BackgroundTasks, HTTPException

import backend
import image_edit
from image_edit import H3_MODEL_ID as H3, IMAGE_EDIT_MODEL_ID as KLEIN
from test_generation_model_settings import CUSTOM_MODEL_SETTINGS
from test_hash_persistence_guards import _FakeConnection, _FakeCursor, _FakePool
from test_image_edit import image_data, request

OWNER = '11111111-1111-4111-8111-111111111111'
P_H3 = 'P-H3-Image'
# generation_models rows in GENERATION_MODEL_COLUMNS order, as the table holds them (migrations 055 and 074).
ROWS = {
    'novaMobianXL_v20': ('novaMobianXL_v20', 'novaMobianXL_v20', 'Illustrious', 4, 15, 5, True, True, True, True, True, 40),
    KLEIN: (KLEIN, 'FLUX.2 klein 4B', 'FLUX.2 klein 4B', 1, 20, 0, True, False, False, True, False, 999),
    H3: (H3, 'MiniMax H3 Image', 'MiniMax H3 Image', 1, 40, 0, True, False, False, True, False, 999),
    'FLUX.2-klein-9B': ('FLUX.2-klein-9B', 'FLUX.2 klein 9B', 'FLUX.2 klein 9B', 1, 20, 0, True, False, False, True, False, 998),
}


class _RowsCursor(_FakeCursor):
    def __init__(self, rows):
        super().__init__()
        self.rows = rows

    async def fetchall(self):
        return list(self.rows)


class _RowsConnection:
    """Stands where backend.db_connection(...) does for the model table: an async context manager whose cursor
    returns the rows."""
    def __init__(self, rows):
        self.connection = _FakeConnection(_RowsCursor(rows))

    def __call__(self, *_args, **_kwargs):
        return self

    async def __aenter__(self):
        return self.connection

    async def __aexit__(self, *_exc):
        return False


def active_rows(*model_ids):
    """Patches for a model table whose active rows are these (the query itself leaves inactive rows out)."""
    rows = [ROWS['novaMobianXL_v20'], *(ROWS[model_id] for model_id in model_ids)]
    return patch.multiple(backend, db_connection=_RowsConnection(rows), db_pool=object())


class WhichEditorIsTheSites(unittest.TestCase):
    def test_h3s_row_wins_over_kleins_and_no_row_means_no_editor(self):
        self.assertEqual(image_edit.SITE_EDITORS, (H3, KLEIN))
        for active, expected in (((KLEIN,), KLEIN), ((H3, KLEIN), H3), ((KLEIN, H3), H3), ((H3,), H3), ((), None),
                                 (('novaMobianXL_v20', 'FLUX.2-klein-9B', P_H3), None)):
            self.assertEqual(image_edit.site_editor_id(active), expected, active)

    def test_h3_as_the_sites_editor_is_listed_as_one(self):
        listed = image_edit.model_settings(40, H3, site_editor=H3)
        self.assertEqual(
            (listed['credit_cost'], listed['evaluation_only'], listed['replaces_site_editor'], listed['prompt_enhancer_default'],
             listed['supports_prompt_enhancer'], listed['default_steps'], listed['display_order'], listed['editor_only']),
            (40, False, False, True, True, 6, 999, True))
        self.assertEqual((listed['max_reference_images'], listed['output_shapes'], listed['numbered_pictures'],
                          listed['reference_short_edge'], listed['supports_extend']),
                         (4, list(image_edit.OUTPUT_SHAPES), True, 1024, True))
        # Klein as the site's editor is what it always was: no rewrite, its own limits.
        klein = image_edit.model_settings(20)
        self.assertEqual((klein['credit_cost'], klein['evaluation_only'], klein['prompt_enhancer_default'], klein['supports_prompt_enhancer'],
                          klein['max_reference_images'], klein['output_shapes'], klein['supports_extend'], klein['default_steps']),
                         (20, False, False, False, 3, [], False, 4))

    def test_only_the_sites_editor_takes_visitors_jobs(self):
        job = request(model=H3, steps=6, queue_type='priority', is_dev_job=True, enhance_prompt=True, output_shape='16:9',
                      reference_images=[image_data(), image_data(), image_data()])
        context = image_edit.validate_request(job, H3)
        # Charged work on the visitors' queue, with everything the editor can do.
        self.assertEqual((job.is_dev_job, job.queue_type, job.width, job.height), (False, 'priority', 2752, 1536))
        self.assertEqual((context['model'], context['steps'], context['enhance_prompt'], context['output_shape']), (H3, 6, True, '16:9'))
        extension = request(model=H3, steps=6, prompt='', extend_image=True, output_shape='21:9', image=image_data((800, 600)))
        self.assertTrue(image_edit.validate_request(extension, H3)['extend'])
        self.assertEqual(extension.prompt, image_edit.EXTEND_INSTRUCTION)
        # Klein is refused once it is not the site's editor, and so is every editor while none is switched on.
        with self.assertRaises(HTTPException) as error:
            image_edit.validate_request(request(), H3)
        self.assertEqual((error.exception.status_code, error.exception.detail), (400, image_edit.RETIRED_MESSAGE))
        for model, steps in ((KLEIN, 4), (H3, 6)):
            with self.assertRaises(HTTPException) as error:
                image_edit.validate_request(request(model=model, steps=steps), None)
            self.assertEqual(error.exception.status_code, 503)
        # Before the switch H3 is refused like a retired model (no development setting names it here).
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS='', IMAGE_EDIT_REPLACEMENT_PREVIEW=''):
            with self.assertRaises(HTTPException) as error:
                image_edit.validate_request(request(model=H3, steps=6), KLEIN)
            self.assertEqual(error.exception.status_code, 400)

    def test_development_settings_naming_the_sites_editor_do_nothing(self):
        # The development backend may still be started with the settings that showed H3 before the switch.
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=f'{H3},{P_H3}', IMAGE_EDIT_REPLACEMENT_PREVIEW=H3):
            self.assertEqual(image_edit.evaluation_model_ids(H3), [P_H3])
            self.assertIsNone(image_edit.replacement_preview_id(H3))
            (beside,) = image_edit.evaluation_model_settings(40, H3)
            self.assertEqual((beside['model_id'], beside['evaluation_only'], beside['credit_cost'], beside['replaces_site_editor']),
                             (P_H3, True, 0, False))
            job = request(model=H3, steps=6, queue_type='priority')
            image_edit.validate_request(job, H3)
            self.assertEqual((job.is_dev_job, job.queue_type), (False, 'priority'))
            test_job = request(model=P_H3, steps=8, queue_type='priority')
            image_edit.validate_request(test_job, H3)
            self.assertEqual((test_job.is_dev_job, test_job.queue_type), (True, 'free'))
            # Before the switch the same settings show H3 in Klein's place, free, as they did.
            self.assertEqual(image_edit.replacement_preview_id(KLEIN), H3)
            preview = next(entry for entry in image_edit.evaluation_model_settings(20, KLEIN) if entry['model_id'] == H3)
            self.assertEqual((preview['evaluation_only'], preview['replaces_site_editor'], preview['credit_cost']), (True, True, 40))


class TheModelTableDecides(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS='', IMAGE_EDIT_REPLACEMENT_PREVIEW='')
        self.env.start(); self.addCleanup(self.env.stop)

    async def editors(self, user={'user_id': OWNER}):
        catalog = await backend.get_generation_model_catalog(user)
        return [(model['model_id'], model['credit_cost'], model['evaluation_only'], model['prompt_enhancer_default'])
                for model in catalog['models'] if model.get('editor_only')]

    async def test_the_catalog_lists_one_editor_the_one_whose_row_is_on(self):
        with active_rows(KLEIN):                                    # today, and after migration 074 (H3's row off)
            self.assertEqual(await self.editors(), [(KLEIN, 20, False, False)])
        with active_rows(KLEIN, H3):                                # H3's row on: H3, whatever Klein's row says
            self.assertEqual(await self.editors(), [(H3, 40, False, True)])
        with active_rows(H3, 'FLUX.2-klein-9B'):                    # a retired model's row is never listed
            self.assertEqual(await self.editors(), [(H3, 40, False, True)])
            self.assertEqual(await self.editors(None), [])          # and no editor for a signed-out visitor
            catalog = await backend.get_generation_model_catalog({'user_id': OWNER})
            self.assertNotIn('MiniMax H3 Image', catalog['supported_lora_base_models'])
            self.assertEqual(catalog['default_model'], 'novaMobianXL_v20')
        with active_rows():                                         # both rows off: no editor
            self.assertEqual(await self.editors(), [])

    async def test_the_price_lookup_follows_the_sites_editor(self):
        with active_rows(H3):
            price = await backend.get_model_credit_cost(H3, {'user_id': OWNER})
            self.assertEqual((price['model'], price['credit_cost']), (H3, 40))
            with self.assertRaises(HTTPException) as error:
                await backend.get_model_credit_cost(KLEIN, {'user_id': OWNER})
            self.assertEqual(error.exception.status_code, 400)
            with self.assertRaises(HTTPException) as error:
                await backend.get_model_credit_cost(H3, None)
            self.assertEqual(error.exception.status_code, 401)
        with active_rows(KLEIN):
            self.assertEqual((await backend.get_model_credit_cost(KLEIN, {'user_id': OWNER}))['credit_cost'], 20)
            with self.assertRaises(HTTPException) as error:
                await backend.get_model_credit_cost(H3, {'user_id': OWNER})
            self.assertEqual(error.exception.status_code, 400)
        with active_rows():
            for model in (KLEIN, H3):
                with self.assertRaises(HTTPException) as error:
                    await backend.get_model_credit_cost(model, {'user_id': OWNER})
                self.assertEqual(error.exception.status_code, 503)

    async def test_an_editor_under_evaluation_stands_beside_the_sites_editor_free(self):
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=f'{H3},{P_H3}', IMAGE_EDIT_REPLACEMENT_PREVIEW=H3):
            with active_rows(H3):
                self.assertEqual(await self.editors(), [(H3, 40, False, True), (P_H3, 0, True, False)])
                self.assertEqual((await backend.get_model_credit_cost(P_H3, {'user_id': OWNER}))['credit_cost'], 0)
            with active_rows(KLEIN):                                # before the switch: the preview, as it was
                self.assertEqual(await self.editors(), [(KLEIN, 20, False, False), (H3, 40, True, True), (P_H3, 0, True, False)])
                self.assertEqual((await backend.get_model_credit_cost(H3, {'user_id': OWNER}))['credit_cost'], 0)


class SubmittingToTheSitesEditor(unittest.IsolatedAsyncioTestCase):
    """submit_job with H3 as the site's editor: the model rows are the catalog fixture, the rest runs for real."""
    def setUp(self):
        for target, replacement in (
                ('get_generation_models', AsyncMock(return_value=[*CUSTOM_MODEL_SETTINGS, image_edit.model_settings(40, H3, site_editor=H3)])),
                ('promptFilter', AsyncMock(side_effect=lambda job, **_: (job.prompt, ''))),
                ('record_attributed_job', AsyncMock(return_value=None)),
                ('use_unmarked_edit_pictures', AsyncMock(return_value=None))):
            patcher = patch.object(backend, target, replacement)
            patcher.start(); self.addCleanup(patcher.stop)
        self.env = patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS='', IMAGE_EDIT_REPLACEMENT_PREVIEW='')
        self.env.start(); self.addCleanup(self.env.stop)

    def job(self, queue='priority', **changes):
        values = dict(model=H3, job_type='instruction_edit', image=image_data(), prompt='Make the jacket blue.',
                      width=512, height=512, seed=1, steps=6, guidance_scale=1, batch_size=1,
                      scheduler=0, negative_prompt='', queue_type=queue, expected_credit_cost=40)
        return backend.JobData(**(values | changes))

    async def submit(self, job, user=None, results=((True, 60, 'ok'), ('job-id',))):
        cursor = _FakeCursor(list(results))
        with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cursor))):
            response = await backend.submit_job(job, BackgroundTasks(), user or {'user_id': OWNER, 'credits': 100})
        return json.loads(response.body), cursor

    async def test_a_priority_edit_is_charged_the_rows_price_and_queued_for_visitors(self):
        response, cursor = await self.submit(self.job(enhance_prompt=True, output_shape='16:9', is_dev_job=True,
                                                      reference_images=[image_data(), image_data(), image_data()]))
        self.assertEqual(response['credits_used'], 40)
        deduction = next(params for sql, params in cursor.execute_calls if 'deduct_credits' in sql)
        self.assertEqual(deduction[1], 40)
        sql, params = next((sql, params) for sql, params in cursor.execute_calls if 'INSERT INTO generation_queue' in sql)
        self.assertEqual(sql.count('%s'), len(params))
        self.assertEqual(params[-3:-1], ('priority', 40))
        self.assertTrue(params[21])                                 # priority ordering
        self.assertFalse(params[22])                                # the visitors' queue, whatever the client sent
        queued = json.loads(params[-1])
        self.assertEqual((queued['model'], queued['steps'], queued['enhance_prompt'], queued['output_shape'], len(queued['reference_images'])),
                         (H3, 6, True, '16:9', 3))
        self.assertEqual((queued['width'], queued['height']), (2752, 1536))

    async def test_the_free_queue_charges_nothing(self):
        response, cursor = await self.submit(self.job('free', expected_credit_cost=None), {'user_id': OWNER, 'credits': 0},
                                             results=(('job-id',),))
        self.assertNotIn('credits_used', response)
        self.assertFalse(any('deduct_credits' in sql for sql, _ in cursor.execute_calls))
        params = next(params for sql, params in cursor.execute_calls if 'INSERT INTO generation_queue' in sql)
        self.assertEqual(params[-3:-1], ('free', 0))
        self.assertFalse(params[22])

    async def test_a_stale_quote_a_low_balance_and_the_old_editor_never_reach_the_database(self):
        cases = [(self.job(expected_credit_cost=20), {'user_id': OWNER, 'credits': 100}, 409),      # Klein's price, quoted before the switch
                 (self.job(expected_credit_cost=None), {'user_id': OWNER, 'credits': 100}, 409),
                 (self.job(), {'user_id': OWNER, 'credits': 39}, 402),
                 (self.job(model=KLEIN, steps=4, expected_credit_cost=20), {'user_id': OWNER, 'credits': 100}, 400),
                 (self.job(model=P_H3, steps=8), {'user_id': OWNER, 'credits': 100}, 400),
                 (self.job(), None, 401),
                 (self.job(), {'user_id': OWNER, 'credits': 100, 'is_banned': True}, 403)]
        for job, user, status in cases:
            cursor = _FakeCursor()
            with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cursor))), self.assertRaises(HTTPException) as error:
                await backend.submit_job(job, BackgroundTasks(), user)
            self.assertEqual(error.exception.status_code, status)
            self.assertEqual(cursor.execute_calls, [])

    async def test_an_editor_under_evaluation_beside_it_stays_free_on_the_test_queue(self):
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=f'{H3},{P_H3}'):
            response, cursor = await self.submit(self.job(model=P_H3, steps=8, expected_credit_cost=0), results=(('job-id',),))
        self.assertNotIn('credits_used', response)
        params = next(params for sql, params in cursor.execute_calls if 'INSERT INTO generation_queue' in sql)
        self.assertEqual(params[-3:-1], ('free', 0))
        self.assertTrue(params[22])                                 # only development workers read it


if __name__ == '__main__':
    unittest.main()
