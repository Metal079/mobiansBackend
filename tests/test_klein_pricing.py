"""Exercise real submit/cost/cancel logic with transaction fixtures, without GPU or credit side effects."""
import json
import os
import unittest
from unittest.mock import AsyncMock, patch
from fastapi import BackgroundTasks, HTTPException
import backend
from image_edit import IMAGE_EDIT_MODEL_ID, model_settings
from test_image_edit import image_data
from test_generation_model_settings import CUSTOM_MODEL_SETTINGS
from test_hash_persistence_guards import _FakeCursor, _FakeConnection, _FakePool, _completed_job_details

OWNER = '11111111-1111-4111-8111-111111111111'


class KleinPricingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, IMAGE_EDIT_EVAL_ENABLED='1', IMAGE_EDIT_EVAL_USER_IDS=OWNER)
        self.env.start(); self.addCleanup(self.env.stop)
        # The active model rows as get_generation_models returns them. Klein's row among them makes Klein the site's
        # editor, at the row's price (tests/test_site_editor.py covers the other editor and the switch between them).
        self.catalog = patch.object(backend, 'get_generation_models', AsyncMock(return_value=[*CUSTOM_MODEL_SETTINGS, model_settings(20)]))
        self.catalog.start(); self.addCleanup(self.catalog.stop)
        self.filter = patch.object(backend, 'promptFilter', AsyncMock(return_value=('Make the shirt red.', '')))
        self.filter.start(); self.addCleanup(self.filter.stop)
        self.attribution = patch.object(backend, 'record_attributed_job', AsyncMock(return_value=None))
        self.attribution.start(); self.addCleanup(self.attribution.stop)

    def job(self, queue='priority', **changes):
        values = dict(model=IMAGE_EDIT_MODEL_ID, job_type='instruction_edit', image=image_data(), prompt='Make the jacket blue.',
                      width=512, height=512, seed=1, steps=4, guidance_scale=1, batch_size=1,
                      scheduler=0, negative_prompt='', queue_type=queue, expected_credit_cost=20)
        return backend.JobData(**(values | changes))

    async def test_single_and_three_image_edits_have_the_same_single_image_price(self):
        for changes in ({}, dict(job_type='instruction_edit', image=image_data(), reference_images=[image_data(), image_data()])):
            cur = _FakeCursor([(True, 80, 'ok'), ('job-id',)])
            with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cur))):
                response = await backend.submit_job(self.job(**changes), BackgroundTasks(), {'user_id': OWNER, 'credits': 100})
            self.assertEqual(json.loads(response.body)['credits_used'], 20)
            deduction = next(params for sql, params in cur.execute_calls if 'deduct_credits' in sql)
            self.assertEqual(deduction[1], 20)
            sql, params = next((sql, params) for sql, params in cur.execute_calls if 'INSERT INTO generation_queue' in sql)
            self.assertEqual(sql.count('%s'), len(params))
            self.assertEqual(params[-3:-1], ('priority', 20))
            self.assertTrue(params[21])  # Priority ordering stays enabled.
            self.assertFalse(params[22])  # Editing work belongs to production.

    async def test_free_queue_does_not_deduct_credits(self):
        cur = _FakeCursor([('job-id',)])
        with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cur))):
            result = await backend.submit_job(self.job('free'), BackgroundTasks(), {'user_id': OWNER, 'credits': 0})
        self.assertNotIn('credits_used', json.loads(result.body))
        self.assertFalse(any('deduct_credits' in sql for sql, _ in cur.execute_calls))

    async def test_retired_models_and_unauthorized_users_never_charge_or_queue(self):
        cases = [(self.job(model=model), {'user_id': OWNER, 'credits':100}, 400)
                 for model in ('FLUX.2-klein-9B', 'Qwen-Image-2.1')]
        cases += [(self.job(), None, 401), (self.job(), {'user_id':OWNER,'credits':100,'is_banned':True}, 403)]
        cases += [(self.job(job_type='txt2img', image=source), {'user_id':OWNER,'credits':100}, 400)
                  for source in (None, image_data())]
        for job, user, status in cases:
            cur = _FakeCursor()
            with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cur))), self.assertRaises(HTTPException) as error:
                await backend.submit_job(job, BackgroundTasks(), user)
            self.assertEqual(error.exception.status_code, status)
            self.assertEqual(cur.execute_calls, [])

    async def test_catalog_and_price_support_an_account_outside_old_allowlist(self):
        settings = [*CUSTOM_MODEL_SETTINGS, model_settings(20)]
        with patch.object(backend, 'get_generation_models', AsyncMock(return_value=settings)):
            catalog = await backend.get_generation_model_catalog({'user_id':'ordinary-account'})
            self.assertIn(IMAGE_EDIT_MODEL_ID, [m['model_id'] for m in catalog['models']])
            editor = next(m for m in catalog['models'] if m['model_id'] == IMAGE_EDIT_MODEL_ID)
            self.assertEqual(editor['supported_operations'], ['instruction_edit'])
            self.assertNotIn('FLUX.2 klein 4B', catalog['supported_lora_base_models'])
            for user in (None, {'user_id':'banned','is_banned':True}):
                hidden = await backend.get_generation_model_catalog(user)
                self.assertNotIn(IMAGE_EDIT_MODEL_ID, [m['model_id'] for m in hidden['models']])

    async def test_inactive_klein_disables_submissions_without_blocking_history(self):
        cur = _FakeCursor()
        with patch.object(backend, 'get_generation_models', AsyncMock(return_value=CUSTOM_MODEL_SETTINGS)), \
             patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cur))):
            for call in (backend.get_image_edit_model_settings(),
                         backend.submit_job(self.job(), BackgroundTasks(), {'user_id': OWNER, 'credits': 100})):
                with self.assertRaises(HTTPException) as error:
                    await call
                self.assertEqual(error.exception.status_code, 503)
        self.assertEqual(cur.execute_calls, [])


    async def test_stale_quote_and_low_balance_never_reach_the_credit_transaction(self):
        for quote, balance, expected in ((15, 100, 409), (None, 100, 409), (20, 19, 402)):
            cur = _FakeCursor()
            with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cur))), self.assertRaises(HTTPException) as error:
                await backend.submit_job(self.job(expected_credit_cost=quote), BackgroundTasks(), {'user_id': OWNER, 'credits': balance})
            self.assertEqual(error.exception.status_code, expected); self.assertEqual(cur.execute_calls, [])

    async def test_cost_endpoint_uses_klein_price_and_requires_sign_in(self):
        price = await backend.get_model_credit_cost(IMAGE_EDIT_MODEL_ID, {'user_id': OWNER})
        self.assertEqual(price['credit_cost'], 20); self.assertEqual(price['model'], IMAGE_EDIT_MODEL_ID)
        with self.assertRaises(HTTPException): await backend.get_model_credit_cost(IMAGE_EDIT_MODEL_ID, None)

    async def test_pending_priority_cancellation_refunds_once(self):
        cur = _FakeCursor([('job-id', OWNER, 'priority', 20), (True, 100, 20)])
        with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cur))):
            result = await backend.cancel_job('job-id', {'user_id': OWNER})
            with self.assertRaises(HTTPException) as error:
                await backend.cancel_job('job-id', {'user_id': OWNER})
        self.assertEqual(json.loads(result.body)['credits_refunded'], 20)
        self.assertEqual(error.exception.status_code, 404)
        self.assertEqual(sum('SELECT * FROM refund_credits' in sql for sql, _ in cur.execute_calls), 1)

    async def test_failed_klein_jobs_use_the_existing_safe_refund_path(self):
        job = {**_completed_job_details(), 'status':'failed', 'model':IMAGE_EDIT_MODEL_ID,
               'user_id':OWNER, 'credit_cost':20, 'error_message':'Controlled failure'}
        cur = _FakeCursor([(True, 100, 20)])
        with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cur))), \
             patch.object(backend, 'get_generation_status_details', AsyncMock(return_value=job)):
            result = await backend.get_job_status(backend.GetJobData(job_id='job-id'), BackgroundTasks(), {'user_id':OWNER})
        response = json.loads(result.body)
        self.assertEqual(response['refund']['credits_refunded'], 20)
        self.assertEqual(response['refund']['new_balance'], 100)
        self.assertTrue(any('safe_refund_credits' in sql for sql, _ in cur.execute_calls))

if __name__ == '__main__': unittest.main()
