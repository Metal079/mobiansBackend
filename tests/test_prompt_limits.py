"""Padded and oversized prompts at submission: the real submit_job with transaction fixtures, no GPU, no charges."""
import json
import re
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fastapi import BackgroundTasks, HTTPException

import backend
import prompt_limits
from krea2 import MODEL_ID as KROMA_MODEL_ID
from prompt_limits import MAX_PROMPT_CHARS, REGIONAL_PREFIX, collapse_long_blank_runs
from regional_payload import MAX_REGION_TEXT_CHARS
from test_generation_model_settings import CUSTOM_MODEL_SETTINGS
from test_hash_persistence_guards import _FakeConnection, _FakeCursor, _FakePool
from test_krea2 import SETTINGS as KROMA_SETTINGS

OWNER = '11111111-1111-4111-8111-111111111111'
PROMPT, IMAGE, MASK, COLOR, CONTROL, NEGATIVE = 0, 2, 4, 5, 6, 9      # positions in the queue insert
GENERATOR_GUARD = Path('D:/mobians_api/mobians_generator/gpu1_39/generation.py')


class CollapseRuleTests(unittest.TestCase):
    def test_only_runs_of_65_or_more_blank_characters_change(self):
        for text in ['', 'a fox', 'a' + ' ' * 64 + 'b', 'line one\n\nline two\t tabbed', 'x' * 9000, ' ' * 64, 'a,\n' * 500]:
            self.assertEqual(collapse_long_blank_runs(text), text)
        self.assertEqual(collapse_long_blank_runs('a' + ' ' * 65 + 'b'), 'a b')
        self.assertEqual(collapse_long_blank_runs('a' + ' \t\n\r\u00a0\u3000' * 20 + 'b'), 'a b')
        self.assertEqual(collapse_long_blank_runs('a' + ' ' * 235_000 + 'b' + ' ' * 70), 'a b ')
        for other in [None, 7, ['a']]:
            self.assertIs(collapse_long_blank_runs(other), other)

    def test_rule_matches_the_generators_guard(self):
        if not GENERATOR_GUARD.is_file():
            self.skipTest('generator source is not on this machine')
        source = GENERATOR_GUARD.read_text(encoding='utf-8')
        pattern = re.search(r'_LONG_BLANK_RUN = re\.compile\(r"([^"]+)"\)', source)
        self.assertIsNotNone(pattern)
        self.assertEqual(pattern.group(1), prompt_limits._LONG_BLANK_RUN.pattern)
        self.assertIn('len(text) > 64', source)


class SubmitPromptLimitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.catalog = AsyncMock(return_value=CUSTOM_MODEL_SETTINGS + [KROMA_SETTINGS])
        for name, mock in [('get_generation_models', self.catalog),
                           ('replace_request_image_with_original_by_hash', AsyncMock(return_value=None)),
                           ('record_attributed_job', AsyncMock(return_value=None)),
                           ('promptFilter', AsyncMock(side_effect=lambda job: (job.prompt, job.negative_prompt)))]:
            patcher = patch.object(backend, name, mock)
            patcher.start(); self.addCleanup(patcher.stop)

    def job(self, **changes):
        return backend.JobData(**(dict(model='customModel', job_type='txt2img', prompt='a blue hedgehog on a beach',
                                       width=512, height=768, seed=1, steps=20, guidance_scale=6, batch_size=4,
                                       scheduler=7, negative_prompt='blurry', queue_type='free') | changes))

    async def submit(self, job, cursor=None, user=None):
        cursor = cursor if cursor is not None else _FakeCursor([('job-id',)])
        with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cursor))):
            response = await backend.submit_job(job, BackgroundTasks(), user or {'user_id': OWNER, 'credits': 0})
        return response, next(params for sql, params in cursor.execute_calls if 'INSERT INTO generation_queue' in sql)

    async def refused(self, job, user=None):
        cursor = _FakeCursor()
        with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cursor))), self.assertRaises(HTTPException) as error:
            await backend.submit_job(job, BackgroundTasks(), user or {'user_id': OWNER, 'credits': 500})
        self.assertEqual(error.exception.status_code, 400)
        self.assertEqual(cursor.execute_calls, [])            # nothing charged, nothing queued
        return error.exception.detail

    async def test_padded_prompts_are_collapsed_before_they_are_queued(self):
        padded = 'a blue hedgehog,' + ' ' * 235_000 + 'on a beach' + '\n' * 70
        _, params = await self.submit(self.job(prompt=padded, negative_prompt='blurry' + '\t' * 90 + 'text'))
        self.assertEqual(params[PROMPT], 'a blue hedgehog, on a beach ')
        self.assertEqual(params[NEGATIVE], 'blurry text')

    async def test_ordinary_prompts_are_stored_byte_for_byte(self):
        for prompt in ['a blue hedgehog on a beach', 'first line\n\nsecond line,  two spaces', 'a' + ' ' * 64 + 'b',
                       'tag, ' * 1500, 'x' * MAX_PROMPT_CHARS]:
            negative = 'blurry,\n lowres'
            _, params = await self.submit(self.job(prompt=prompt, negative_prompt=negative))
            self.assertEqual(params[PROMPT], prompt)
            self.assertEqual(params[NEGATIVE], negative)

    async def test_oversized_text_is_refused_before_any_lookup_charge_or_insert(self):
        long = 'x' * (MAX_PROMPT_CHARS + 1)
        region_long = 'x' * (MAX_REGION_TEXT_CHARS + 1)        # regional prompts have their own, lower limit
        region = lambda **fields: {'enabled': True, 'regions': [dict({'prompt': 'a tree', 'x': 0, 'y': 0}, **fields)]}
        cases = [(dict(prompt=long), 'Prompts', MAX_PROMPT_CHARS),
                 (dict(negative_prompt=long), 'Negative prompts', MAX_PROMPT_CHARS),
                 (dict(dynamic_prompting={'enabled': True, 'template': long}), 'Dynamic prompt templates', MAX_PROMPT_CHARS),
                 (dict(regional_prompting=region(prompt=region_long)), 'Regional prompts', MAX_REGION_TEXT_CHARS),
                 (dict(regional_prompting=region(negative_prompt=region_long)), 'Regional prompts', MAX_REGION_TEXT_CHARS),
                 (dict(control_image=REGIONAL_PREFIX + json.dumps(region(prompt=region_long))), 'Regional prompts',
                  MAX_REGION_TEXT_CHARS)]
        for changes, subject, limit in cases:
            for queue in ('free', 'priority'):
                with self.subTest(subject=subject, queue=queue):
                    self.catalog.reset_mock()
                    detail = await self.refused(self.job(queue_type=queue, **changes))
                    self.assertEqual(detail, f'{subject} must be at most {limit:,} characters.')
                    self.catalog.assert_not_awaited()

    async def test_disabled_regional_settings_are_not_length_checked_or_queued(self):
        disabled = {'enabled': False, 'regions': [{'prompt': 'x' * (MAX_REGION_TEXT_CHARS + 1)}]}
        response, params = await self.submit(self.job(regional_prompting=disabled))
        self.assertIsNone(params[CONTROL])
        self.assertEqual(json.loads(response.body)['regional'],
                         {'applied': False, 'regions': 0, 'removed_empty': 0, 'reason': 'disabled'})

    async def test_padding_does_not_count_towards_the_limit(self):
        nearly_full = 'x' * (MAX_PROMPT_CHARS - 10)
        _, params = await self.submit(self.job(prompt=nearly_full + ' ' * 50_000 + 'tail'))
        self.assertEqual(params[PROMPT], nearly_full + ' tail')

    async def test_padded_regional_prompts_are_collapsed_in_the_stored_settings(self):
        regions = {'enabled': True, 'regions': [{'prompt': 'a tree' + ' ' * 9000 + 'in bloom', 'negative_prompt': 'x' + '\n' * 100 + 'y',
                                                'x': 0, 'y': 0, 'width': .5, 'height': .5}]}
        _, params = await self.submit(self.job(regional_prompting=regions))
        stored = json.loads(params[CONTROL][len(REGIONAL_PREFIX):])
        self.assertEqual(stored['regions'][0]['prompt'], 'a tree in bloom')
        self.assertEqual(stored['regions'][0]['negative_prompt'], 'x y')
        self.assertEqual(stored['regions'][0]['width'], .5)

        direct = REGIONAL_PREFIX + json.dumps({'enabled': True, 'regions': [{'prompt': 'a' + ' ' * 9000 + 'b'}]})
        _, params = await self.submit(self.job(control_image=direct))
        self.assertEqual(json.loads(params[CONTROL][len(REGIONAL_PREFIX):])['regions'][0]['prompt'], 'a b')

    async def test_other_control_images_and_images_are_left_alone(self):
        blob = 'data:image/png;base64,' + 'A' * 20_000
        _, params = await self.submit(self.job(control_image=blob))
        self.assertEqual(params[CONTROL], blob)

    async def test_malformed_prefixed_regional_settings_are_refused(self):
        # Deliberate change (regional prompting v2): these used to be queued verbatim and failed on the worker.
        for control, message in [(REGIONAL_PREFIX + 'not json', 'Regional prompt settings are not valid JSON.'),
                                 (REGIONAL_PREFIX + '[1]', 'Regional prompt settings must be a JSON object.')]:
            with self.subTest(control=control):
                self.assertEqual(await self.refused(self.job(control_image=control)), message)

    async def test_dynamic_expansion_past_the_limit_is_refused_before_charging(self):
        expansion = SimpleNamespace(expanded_prompt='y' * (MAX_PROMPT_CHARS + 1), seed=7, selected_preview_index=0)
        with patch.object(backend, '_load_dynamic_prompt_assets', AsyncMock(return_value=backend._fallback_dynamic_prompt_assets())), \
             patch.object(backend, 'expand_dynamic_prompt', Mock(return_value=expansion)):
            detail = await self.refused(self.job(prompt='a {red|blue} vase', queue_type='priority',
                                                 dynamic_prompting={'enabled': True, 'expansion_seed': 7}))
        self.assertEqual(detail, 'Prompts must be at most 8,000 characters after dynamic prompts are expanded.')

    async def test_dynamic_expansion_within_the_limit_still_queues(self):
        with patch.object(backend, '_load_dynamic_prompt_assets', AsyncMock(return_value=backend._fallback_dynamic_prompt_assets())):
            response, params = await self.submit(self.job(prompt='a {red|blue} vase', dynamic_prompting={'enabled': True, 'expansion_seed': 7}))
        self.assertIn(params[PROMPT], ['a red vase', 'a blue vase'])
        self.assertEqual(json.loads(response.body)['expanded_prompt'], params[PROMPT])

    async def test_priority_job_with_a_padded_prompt_is_charged_once_and_queued_clean(self):
        cursor = _FakeCursor([(True, 82, 'ok'), ('job-id',)])
        response, params = await self.submit(self.job(prompt='a fox' + ' ' * 100_000 + 'running', queue_type='priority'),
                                             cursor, {'user_id': OWNER, 'credits': 100})
        self.assertEqual(params[PROMPT], 'a fox running')
        self.assertEqual(len([1 for sql, _ in cursor.execute_calls if 'deduct_credits' in sql]), 1)
        self.assertEqual(json.loads(response.body)['credits_used'], 18)

    async def post(self, payload):
        """One anonymous HTTP request through the whole app (routing, body parsing, error handlers), with no server."""
        body, sent = json.dumps(payload).encode(), []
        scope = {'type': 'http', 'asgi': {'version': '3.0'}, 'http_version': '1.1', 'method': 'POST', 'scheme': 'http',
                 'path': '/submit_job/', 'raw_path': b'/submit_job/', 'query_string': b'', 'root_path': '',
                 'headers': [(b'host', b'testserver'), (b'content-type', b'application/json'), (b'content-length', str(len(body)).encode())],
                 'client': ('127.0.0.1', 50000), 'server': ('testserver', 80)}
        messages = iter([{'type': 'http.request', 'body': body, 'more_body': False}])

        async def receive():
            return next(messages, {'type': 'http.disconnect'})

        async def send(message):
            sent.append(message)

        await backend.app(scope, receive, send)
        status = next(message['status'] for message in sent if message['type'] == 'http.response.start')
        return status, json.loads(b''.join(message.get('body', b'') for message in sent if message['type'] == 'http.response.body'))

    async def test_http_answers_are_what_the_site_displays(self):
        request = dict(model='customModel', job_type='txt2img', width=512, height=768, seed=1, steps=20, guidance_scale=6,
                       batch_size=4, scheduler=7, negative_prompt='blurry', queue_type='free')
        cursor = _FakeCursor([('job-id',)])
        with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cursor))):
            status, answer = await self.post(request | {'prompt': 'x' * (MAX_PROMPT_CHARS + 1)})
            self.assertEqual((status, answer), (400, {'detail': 'Prompts must be at most 8,000 characters.'}))
            self.assertEqual(cursor.execute_calls, [])
            status, answer = await self.post(request | {'prompt': 'a blue hedgehog' + ' ' * 200_000 + 'on a beach'})
            self.assertEqual((status, answer), (200, {'job_id': 'job-id', 'queue_type': 'free'}))
        stored = next(params for sql, params in cursor.execute_calls if 'INSERT INTO generation_queue' in sql)
        self.assertEqual(stored[PROMPT], 'a blue hedgehog on a beach')

    async def test_kroma_counts_its_own_limit_after_padding_is_removed(self):
        padded = 'A fox in a blue coat' + ' ' * 5000 + 'at dusk'
        _, params = await self.submit(self.job(model=KROMA_MODEL_ID, prompt=padded, negative_prompt='', guidance_scale=1))
        self.assertEqual(params[PROMPT], 'A fox in a blue coat at dusk')
        detail = await self.refused(self.job(model=KROMA_MODEL_ID, prompt='x' * 4001, negative_prompt='', guidance_scale=1))
        self.assertEqual(detail, 'Enter a prompt of 1–4000 characters.')


if __name__ == '__main__':
    unittest.main()
