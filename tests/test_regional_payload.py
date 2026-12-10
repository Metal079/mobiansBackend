"""Regional prompting v2 (SPEC artifacts/regional_prompting_20261117/SPEC.md, sections 1 and 4).

Unit tests of regional_payload, plus the real submit_job, /models and /regional-presets driven with the repo's
transaction fakes: no database, no GPU, no charges.
"""
import json
import time
import unittest
from datetime import datetime
from unittest.mock import AsyncMock, patch

from fastapi import BackgroundTasks, HTTPException

import backend
import krea2
import regional_payload as rp
from regional_payload import REGIONAL_PREFIX, normalize_regional_payload
from test_hash_persistence_guards import _FakeConnection, _FakeCursor, _FakePool
from test_krea2 import SETTINGS as KROMA_SETTINGS

OWNER = '11111111-1111-4111-8111-111111111111'
PROMPT, CONTROL, NEGATIVE = 0, 6, 9      # positions in the queue insert
SDXL = dict(model_id='novaMobianXL_v20', display_name='nova', base_model='Illustrious', default_cfg=4,
            credit_cost=15, lora_credit_cost=5, supports_sdxl_resolution=True, supports_regional_prompting=True,
            supports_upscale=True, is_active=True, is_default=True, display_order=1)
ANIMA = dict(SDXL, model_id='novaAnimeAM_v40', base_model='Anima', is_default=False, credit_cost=20)
SD15 = dict(SDXL, model_id='sonicDiffusionV4', base_model='SD 1.5', supports_regional_prompting=False,
            is_default=False, credit_cost=10, lora_credit_cost=2)
CATALOG = [SDXL, ANIMA, SD15, KROMA_SETTINGS]
SAFETY_NEGATIVE = '(cleavage), navel, 3d, blush, sweat, ((underwear)), (bikini), (nipples), sex, (breasts), nude, '


def region(**fields):
    return dict({'id': 'r', 'prompt': 'a red fox', 'negative_prompt': '', 'x': 0, 'y': 0, 'width': .5, 'height': 1,
                 'denoise_strength': 1, 'feather': 32, 'opacity': 1, 'inherit_base_prompt': False}, **fields)


def v1(*regions):
    return {'enabled': True, 'regions': list(regions)}


def v2(*regions, **settings):
    return dict({'enabled': True, 'version': 2, 'regions': list(regions)}, **settings)


def refusal(callable_, *args, **kwargs):
    try:
        callable_(*args, **kwargs)
    except HTTPException as exc:
        return exc.status_code, exc.detail
    raise AssertionError('expected a 400')


class NormalisationTests(unittest.TestCase):
    def test_version_one_is_upgraded_with_the_version_one_meaning_and_fields(self):
        result = normalize_regional_payload(v1({'prompt': ' 1girl, red hair ', 'x': .1, 'y': .2, 'width': .3,
                                                'height': .4, 'denoise_strength': .5, 'opacity': .8,
                                                'strength': .1, 'separation_hint': 'x'}),
                                            default_feather=6)
        payload = result.payload
        self.assertEqual({k: payload[k] for k in ('enabled', 'version', 'separation', 'layout_hints')},
                         {'enabled': True, 'version': 2, 'separation': 'balanced', 'layout_hints': False})
        (out,) = payload['regions']
        self.assertEqual(out['prompt'], '1girl, red hair')
        self.assertAlmostEqual(out['strength'], .4)               # denoise * opacity; v1 has no strength
        self.assertAlmostEqual(out['denoise_strength'], .4)       # v1 workers read the same number
        self.assertEqual(out['opacity'], 1.0)
        self.assertEqual(out['feather'], 6)                       # SDXL/Anima worker default
        self.assertIs(out['inherit_base_prompt'], True)           # what the worker always did
        self.assertEqual(out['id'], 'r-1')
        self.assertEqual(set(out), {'id', 'name', 'prompt', 'negative_prompt', 'x', 'y', 'width', 'height', 'strength',
                                    'feather', 'inherit_base_prompt', 'denoise_strength', 'opacity', 'loras'})
        self.assertEqual(out['loras'], [])
        # Version 1 ignores version-2-only settings.
        hybrid = normalize_regional_payload(dict(v1(region()), separation='strict', layout_hints=True)).payload
        self.assertEqual((hybrid['separation'], hybrid['layout_hints']), ('balanced', False))

    def test_version_two_keeps_its_settings_and_writes_strength_into_the_v1_fields(self):
        payload = normalize_regional_payload(v2(region(name='Left character', strength=.7, denoise_strength=.2,
                                                       opacity=.3, feather=24.4, inherit_base_prompt=True),
                                                separation='Strict', layout_hints=True), default_feather=6).payload
        self.assertEqual((payload['separation'], payload['layout_hints']), ('strict', True))
        (out,) = payload['regions']
        self.assertEqual((out['name'], out['strength'], out['denoise_strength'], out['opacity'], out['feather']),
                         ('Left character', .7, .7, 1.0, 24))
        # Version 2: a missing feather is the editor's default (24), whatever the family's v1 default is.
        missing = normalize_regional_payload(v2({'prompt': 'a'}), default_feather=32).payload['regions'][0]
        self.assertEqual((missing['strength'], missing['feather'], missing['width'], missing['height']), (1.0, 24, .25, .25))
        missing6 = normalize_regional_payload(v2({'prompt': 'a'}), default_feather=6).payload['regions'][0]
        self.assertEqual(missing6['feather'], 24)
        v1_missing = normalize_regional_payload({'enabled': True, 'regions': [{'prompt': 'a'}]},
                                                default_feather=32).payload['regions'][0]
        self.assertEqual(v1_missing['feather'], 32)               # version 1 keeps the family's old default

    def test_canonical_payload_is_a_fixed_point(self):
        first = normalize_regional_payload(v1(region(), region(id='b', x=.5, prompt='a blue cat'))).payload
        self.assertEqual(normalize_regional_payload(json.loads(json.dumps(first))).payload, first)
        krea = normalize_regional_payload(first, limits=krea2.REGION_LIMITS, default_feather=32).payload
        self.assertEqual(krea, first)

    def test_unknown_keys_never_reach_a_worker(self):
        payload = normalize_regional_payload(v2(region(loras=[{'file_path': 'C:/evil.safetensors'}], mask='data:',
                                                       z=3), mode='attention_couple')).payload
        self.assertNotIn('mode', payload)
        self.assertFalse({'mask', 'z'} & set(payload['regions'][0]))
        # Models without LoRAs per region drop them unread; with them, a LoRA must name a catalog row.
        self.assertEqual(payload['regions'][0]['loras'], [])
        self.assertEqual(refusal(normalize_regional_payload, v2(region(loras=[{'file_path': 'C:/evil.safetensors'}])),
                                 region_loras=True), (400, 'Region 1 LoRA: choose a LoRA from the catalog.'))

    def test_limits_and_bad_types_are_precise_400s(self):
        cases = [
            ([1], 'Regional prompt settings must be a JSON object.'),
            ({'enabled': 'yes', 'regions': []}, 'Regional prompt settings: enabled must be true or false.'),
            (dict(v1(region()), version=3), 'Regional prompt settings: version must be 1 or 2.'),
            (v2(region(), separation='hard'), 'Regional prompt settings: separation must be soft, balanced or strict.'),
            (v2(region(), layout_hints='yes'), 'Regional prompt settings: layout_hints must be true or false.'),
            ({'enabled': True, 'regions': 'oops'}, 'Regional prompt settings: regions must be a list.'),
            (v1(*[region()] * 9), 'Use at most 8 regions (this request has 9).'),
            (v1(region(), 'just a string'), 'Region 2 must be an object with a prompt and a position.'),
            (v1(region(prompt=5)), 'Region 1: prompt must be text.'),
            (v1(region(prompt='x' * 4001)), 'Region 1: prompt must be at most 4,000 characters.'),
            (v1(region(negative_prompt='x' * 4001)), 'Region 1: negative prompt must be at most 4,000 characters.'),
            (v2(region(name='n' * 61)), 'Region 1: name must be at most 60 characters.'),
            (v1(region(id={'a': 1})), 'Region 1: id must be text.'),
            (v1(region(feather='abc')), 'Region 1: feather must be a number.'),
            (v1(region(x='left')), 'Region 1: x must be a number.'),
            (v1(region(x=True)), 'Region 1: x must be a number.'),
            (v1(region(width=float('nan'))), 'Region 1: width must be a finite number.'),
            (v1(region(height=float('inf'))), 'Region 1: height must be a finite number.'),
            (v1(region(width=.02)), 'Region 1: width must be between 0.03 and 1.'),
            (v1(region(feather=161)), 'Region 1: feather must be between 0 and 160.'),
            (v1(region(opacity=-.1)), 'Region 1: opacity must be between 0 and 1.'),
            (v2(region(strength=1.5)), 'Region 1: strength must be between 0 and 1.'),
            (v1(region(inherit_base_prompt='yes')), 'Region 1: inherit_base_prompt must be true or false.'),
        ]
        for raw, message in cases:
            with self.subTest(message=message):
                self.assertEqual(refusal(normalize_regional_payload, raw), (400, message))

    def test_five_thousand_regions_are_refused_without_reading_them(self):
        started = time.perf_counter()
        status, detail = refusal(normalize_regional_payload, v1(*[region(prompt=f'thing {i}') for i in range(5000)]))
        self.assertEqual((status, detail), (400, 'Use at most 8 regions (this request has 5000).'))
        self.assertLess(time.perf_counter() - started, .5)

    def test_long_ids_are_cut_not_refused(self):
        self.assertEqual(normalize_regional_payload(v1(region(id='i' * 50))).payload['regions'][0]['id'], 'i' * 40)
        self.assertEqual(normalize_regional_payload(v1(region(id=7))).payload['regions'][0]['id'], '7')

    def test_float_noise_is_clamped_and_boxes_slide_back_inside(self):
        out = normalize_regional_payload(v1(region(x=.8, width=.4, y=1.0000001, height=.0299999))).payload['regions'][0]
        self.assertAlmostEqual(out['x'], .6)
        self.assertEqual(out['height'], .03)
        self.assertAlmostEqual(out['y'], .97)

    def test_empty_and_switched_off_regions_are_removed_and_counted(self):
        result = normalize_regional_payload(v2(region(prompt='  '), region(prompt='a cat', strength=0),
                                               region(prompt='a dog', id='keep')))
        self.assertEqual([r['id'] for r in result.payload['regions']], ['keep'])
        self.assertEqual((result.removed_empty, result.removed_off), (1, 1))
        none_left = normalize_regional_payload(v1(region(prompt=''), region(prompt=None)))
        self.assertEqual(none_left.payload, {'enabled': False, 'regions': []})
        self.assertEqual(none_left.removed_empty, 2)
        # v1: denoise 0 or opacity 0 also means off (it used to break v1 SDXL workers)
        self.assertEqual(normalize_regional_payload(v1(region(denoise_strength=0))).removed_off, 1)

    def test_disabled_settings_are_not_read(self):
        for raw in [None, {'enabled': False, 'regions': 'oops'}, {'regions': [1, 2]}, {'enabled': 0}]:
            self.assertEqual(normalize_regional_payload(raw).payload, {'enabled': False, 'regions': []})

    def test_kroma_moves_accepted_values_into_its_worker_range(self):
        shared = normalize_regional_payload(v1(region(width=.04, feather=100))).payload
        self.assertEqual((shared['regions'][0]['width'], shared['regions'][0]['feather']), (.04, 100))
        # The site allows 3% boxes and 160 px edges for every model; Kroma's v1 worker fails a job under 5% / over 96.
        kroma = normalize_regional_payload(v2(region(x=.97, width=.03, height=.04, feather=160)),
                                           limits=krea2.REGION_LIMITS).payload['regions'][0]
        self.assertEqual((kroma['width'], kroma['height'], kroma['feather']), (.05, .05, 96))
        self.assertAlmostEqual(kroma['x'], .95)                   # widened box slides back inside
        # Outside the shared range it is still a 400, for Kroma too.
        for changes, message in [(dict(width=.02), 'Region 1: width must be between 0.03 and 1.'),
                                 (dict(feather=161), 'Region 1: feather must be between 0 and 160.')]:
            self.assertEqual(refusal(normalize_regional_payload, v1(region(**changes)), limits=krea2.REGION_LIMITS),
                             (400, message))

    def test_repeated_ids_get_a_suffix(self):
        regions = normalize_regional_payload(v2(region(id='a'), region(id='a'), region(), region(id='r-4'))).payload['regions']
        self.assertEqual([r['id'] for r in regions], ['a', 'a-2', 'r', 'r-4'])
        long = normalize_regional_payload(v2(region(id='i' * 40), region(id='i' * 45))).payload['regions']
        self.assertEqual((long[0]['id'], long[1]['id']), ('i' * 40, 'i' * 38 + '-2'))

    def test_huge_integers_are_400s_not_500s(self):
        self.assertEqual(refusal(normalize_regional_payload, v1(region(x=10 ** 400))),
                         (400, 'Region 1: x must be a finite number.'))
        self.assertEqual(refusal(normalize_regional_payload, dict(v1(region()), version=10 ** 400)),
                         (400, 'Regional prompt settings: version must be 1 or 2.'))
        self.assertEqual(rp.sanitize_preset_settings(10 ** 400, None, None), {})
        self.assertEqual(rp.sanitize_preset_region(region(width=10 ** 400), 0)['width'], .25)

    def test_serialised_payload_is_standard_json(self):
        payload = normalize_regional_payload(v1(region())).payload
        text = rp.serialize_regional_payload(payload)
        self.assertTrue(text.startswith(REGIONAL_PREFIX))
        self.assertEqual(json.loads(text[len(REGIONAL_PREFIX):]), payload)
        self.assertIsNone(rp.serialize_regional_payload({'enabled': False, 'regions': []}))
        self.assertIsNone(rp.serialize_regional_payload(None))


class LegacyControlImageTests(unittest.TestCase):
    def job(self, **fields):
        return type('Job', (), dict({'regional_prompting': None, 'control_image': None}, **fields))()

    def test_enabled_regional_prompting_wins_and_the_prefix_is_consumed(self):
        job = self.job(regional_prompting=v1(region()), control_image=REGIONAL_PREFIX + 'not json')
        raw, present = rp.take_regional_input(job)
        self.assertEqual((raw, present, job.control_image), (v1(region()), True, None))

    def test_prefixed_control_image_is_used_when_regional_prompting_is_off_or_absent(self):
        control = REGIONAL_PREFIX + json.dumps(v1(region(prompt='from control')))
        for regional in (None, {'enabled': False, 'regions': []}):
            job = self.job(regional_prompting=regional, control_image=control)
            raw, present = rp.take_regional_input(job)
            self.assertEqual(raw['regions'][0]['prompt'], 'from control')
            self.assertIsNone(job.control_image)

    def test_other_control_images_are_left_alone_and_bad_json_is_a_400(self):
        job = self.job(control_image='data:image/png;base64,AAAA')
        self.assertEqual(rp.take_regional_input(job), (None, False))
        self.assertEqual(job.control_image, 'data:image/png;base64,AAAA')
        self.assertEqual(refusal(rp.take_regional_input, self.job(control_image=REGIONAL_PREFIX + '{')),
                         (400, 'Regional prompt settings are not valid JSON.'))
        deep = REGIONAL_PREFIX + '[' * 200_000 + ']' * 200_000
        self.assertEqual(refusal(rp.take_regional_input, self.job(control_image=deep)),
                         (400, 'Regional prompt settings are not valid JSON.'))

    def test_unsupported_model_never_reads_the_control_image(self):
        job = self.job(control_image=REGIONAL_PREFIX + 'not json')
        outcome = rp.prepare_job_regional(job, SD15)
        self.assertEqual((job.regional_prompting, job.control_image, outcome.reason),
                         ({'enabled': False, 'regions': []}, None, 'model_not_supported'))
        self.assertEqual(refusal(rp.prepare_job_regional, self.job(control_image=REGIONAL_PREFIX + 'not json'), SDXL),
                         (400, 'Regional prompt settings are not valid JSON.'))


class CapabilityTests(unittest.TestCase):
    def test_capabilities_per_family(self):
        self.assertEqual(rp.regional_capabilities(SDXL), {
            'supported': True, 'max_regions': 8, 'negative_prompts': True, 'layout_hints': False,
            'job_types': ['txt2img', 'img2img', 'inpainting', 'upscale', 'txt2img_upscale'],
            'region_loras': True, 'max_region_loras': 2, 'max_total_loras': 3})
        self.assertEqual(rp.regional_capabilities(ANIMA)['layout_hints'], False)
        krea = rp.regional_capabilities(KROMA_SETTINGS)
        self.assertEqual((krea['supported'], krea['negative_prompts'], krea['layout_hints']), (True, False, True))
        self.assertEqual(krea['job_types'], KROMA_SETTINGS['supported_operations'])
        self.assertEqual(rp.regional_capabilities(SD15), {'supported': False, 'max_regions': 0, 'negative_prompts': False,
                                                         'layout_hints': False, 'job_types': [], 'region_loras': False,
                                                         'max_region_loras': 0, 'max_total_loras': 3})
        self.assertEqual((rp.default_feather_for(SDXL), rp.default_feather_for(KROMA_SETTINGS)), (6, 32))

    def test_job_types_outside_the_model_list_disable_the_payload(self):
        model = dict(SDXL, supported_operations=['txt2img'])
        job = type('Job', (), {'job_type': 'img2img', 'regional_prompting': normalize_regional_payload(v1(region())).payload})()
        outcome = rp.RegionalOutcome(requested=True)
        rp.restrict_regional_job_type(job, model, outcome)
        self.assertEqual(job.regional_prompting, {'enabled': False, 'regions': []})
        self.assertEqual(outcome.response(job.regional_prompting)['reason'], 'job_type_not_supported')


# -- LoRAs per region --------------------------------------------------------------------------------------------

LORA_ROWS = [  # lora_metadata stand-in
    dict(id=11, version_id=1101, name='Amy Rose', version='v2', base_model='Illustrious',
         file_path='loras/amy_v2.safetensors', is_active=True),
    dict(id=12, version_id=1201, name='Shadow', version='v1', base_model='Illustrious',
         file_path='loras/shadow.safetensors', is_active=True),
    dict(id=13, version_id=1301, name='Pony Tails', version='v1', base_model='Pony',
         file_path='loras/tails.safetensors', is_active=True),
    dict(id=14, version_id=1401, name='No File', version='v1', base_model='Illustrious', file_path=None, is_active=True),
    dict(id=15, version_id=1501, name='Anima Cream', version='v1', base_model='Anima',
         file_path='loras/cream.safetensors', is_active=True),
    dict(id=16, version_id=1601, name='Retired', version='v1', base_model='Illustrious',
         file_path='loras/old.safetensors', is_active=False),
    dict(id=17, version_id=1701, name='Knuckles', version='v3', base_model='Illustrious',
         file_path='loras/knuckles.safetensors', is_active=True),
    dict(id=18, version_id=1801, name='Rouge', version='v1', base_model='Illustrious',
         file_path='loras/rouge.safetensors', is_active=True),
    dict(id=19, version_id=1901, name='Sonic', version='v1', base_model='Illustrious',
         file_path='loras/sonic.safetensors', is_active=True),
]
JOB_AMY = dict(id=11, version_id=1101, name='Amy Rose', version='v2', file_path='loras/amy_v2.safetensors', strength=1)
JOB_STYLE = dict(id=21, version_id=2101, name='Style', version='v1', file_path='loras/style.safetensors', strength=1)


class FakeLoraTable:
    """fetch_rows stand-in: answers like the SELECT in backend.fetch_region_lora_rows and records each call."""

    def __init__(self, rows=LORA_ROWS):
        self.rows, self.calls = rows, []

    async def __call__(self, version_ids, row_ids):
        self.calls.append((list(version_ids), list(row_ids)))
        return [dict(row) for row in self.rows if row['version_id'] in version_ids or row['id'] in row_ids]


def lora(**fields):
    return dict(fields)


class RegionLoraUnitTests(unittest.IsolatedAsyncioTestCase):
    async def resolve(self, raw, model=SDXL, job_loras=None, table=None):
        job = type('Job', (), {'regional_prompting': raw, 'control_image': None, 'job_type': 'txt2img'})()
        outcome = rp.prepare_job_regional(job, model)
        await rp.resolve_region_loras(job.regional_prompting, job_loras=job_loras or [], model_setting=model,
                                      fetch_rows=table or FakeLoraTable(), outcome=outcome)
        return job.regional_prompting, outcome

    async def test_requests_are_validated_before_any_lookup(self):
        cases = [
            (region(loras='oops'), 'Region 1: loras must be a list.'),
            (region(loras=[lora(id=11), lora(id=12), lora(id=17)]),
             'Region 1: use at most 2 LoRAs per region (this one has 3).'),
            (region(loras=['amy']), 'Region 1 LoRA: choose a LoRA from the catalog.'),
            (region(loras=[lora(name='Amy Rose', file_path='C:/amy.safetensors')]),
             'Region 1 LoRA: choose a LoRA from the catalog.'),
            (region(loras=[lora(id='eleven')]), 'Region 1 LoRA: the LoRA id must be a whole number.'),
            (region(loras=[lora(id=True)]), 'Region 1 LoRA: the LoRA id must be a whole number.'),
            (region(loras=[lora(version_id=2 ** 64)]), 'Region 1 LoRA: the LoRA id must be a whole number.'),
            (region(loras=[lora(id=11, strength=1.6)]), 'Region 1 LoRA: strength must be between 0 and 1.5.'),
            (region(loras=[lora(id=11, strength='strong')]), 'Region 1 LoRA: strength must be a number.'),
            (region(loras=[lora(id=11, strength=float('nan'))]), 'Region 1 LoRA: strength must be a finite number.'),
        ]
        for item, message in cases:
            with self.subTest(message=message):
                self.assertEqual(refusal(normalize_regional_payload, v2(item), region_loras=True), (400, message))

    async def test_resolution_by_version_id_then_id_and_the_database_wins(self):
        table = FakeLoraTable()
        payload, outcome = await self.resolve(v2(
            region(loras=[lora(version_id=1101, id=999, name='Fake', version='x', file_path='C:/evil.safetensors',
                               base_model='Illustrious', strength=.6)]),
            region(id='b', prompt='a dark hedgehog', loras=[lora(id='12', name='Not Shadow')])), table=table)
        first, second = (item['loras'] for item in payload['regions'])
        self.assertEqual(first, [{'id': 11, 'version_id': 1101, 'name': 'Amy Rose', 'version': 'v2',
                                  'file_path': 'loras/amy_v2.safetensors', 'strength': .6}])
        self.assertEqual(second, [{'id': 12, 'version_id': 1201, 'name': 'Shadow', 'version': 'v1',
                                   'file_path': 'loras/shadow.safetensors', 'strength': .8}])   # default strength
        self.assertEqual(table.calls, [([1101], [12, 999])])                                     # one query
        self.assertEqual(outcome.response(payload)['region_loras'], 2)

    async def test_strength_zero_entries_do_nothing_and_cost_nothing(self):
        payload, _ = await self.resolve(v2(region(loras=[lora(id=11, strength=0), lora(id=12)])))
        self.assertEqual([entry['name'] for entry in payload['regions'][0]['loras']], ['Shadow'])

    async def test_without_requests_no_lookup_happens(self):
        table = FakeLoraTable()
        payload, outcome = await self.resolve(v2(region()), table=table)
        self.assertEqual((table.calls, payload['regions'][0]['loras']), ([], []))
        self.assertNotIn('region_loras', outcome.response(payload))   # no new keys for requests without them

    async def test_capabilities_say_which_models_take_region_loras(self):
        self.assertEqual([rp.model_supports_region_loras(m) for m in (SDXL, ANIMA, KROMA_SETTINGS, SD15)],
                         [True, True, False, False])
        self.assertFalse(rp.model_supports_region_loras(dict(SDXL, supports_loras=False)))
        self.assertEqual(rp.regional_capabilities(KROMA_SETTINGS)['region_loras'], False)
        self.assertEqual(rp.regional_capabilities(KROMA_SETTINGS)['max_region_loras'], 0)
        self.assertEqual(rp.regional_capabilities(ANIMA)['max_region_loras'], 2)
        self.assertEqual(rp.max_job_loras(dict(SDXL, max_loras=6)), 6)

    def test_credit_cost_counts_region_entries_like_job_loras(self):
        entries = [{'id': 11}, {'id': 12}]
        self.assertEqual(backend._calculate_model_credit_cost(SDXL, [JOB_STYLE], 1, entries), 15 + 3 * 5)
        self.assertEqual(backend._calculate_model_credit_cost(SDXL, [JOB_STYLE], 4, entries), (15 + 3 * 5) * 4)
        self.assertEqual(backend._calculate_model_credit_cost(SDXL, None, 1, None), 15)   # unchanged rule
        payload = {'enabled': True, 'regions': [{'loras': entries}, {'loras': []}, {'prompt': 'no key'}]}
        self.assertEqual(rp.regional_lora_entries(payload), entries)
        self.assertEqual(rp.regional_lora_entries({'enabled': False, 'regions': [{'loras': entries}]}), [])

    def test_unresolved_requests_never_reach_a_worker(self):
        payload = normalize_regional_payload(v2(region(loras=[lora(id=11)])), region_loras=True).payload
        self.assertEqual(payload['regions'][0]['loras'][0]['id'], 11)
        stored = json.loads(rp.serialize_regional_payload(payload)[len(REGIONAL_PREFIX):])
        self.assertEqual(stored['regions'][0]['loras'], [])

    async def test_catalog_lookup_is_one_read_only_select(self):
        class Cursor(_FakeCursor):
            async def fetchall(self):
                return [(11, 1101, 'Amy Rose', 'v2', 'Illustrious', 'loras/amy_v2.safetensors', True)]

        cursor = Cursor()
        with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cursor))):
            rows = await backend.fetch_region_lora_rows([1101], [12])
            self.assertEqual(await backend.fetch_region_lora_rows([], []), [])
        self.assertEqual(rows, [{'id': 11, 'version_id': 1101, 'name': 'Amy Rose', 'version': 'v2',
                                 'base_model': 'Illustrious', 'file_path': 'loras/amy_v2.safetensors', 'is_active': True}])
        ((sql, params),) = cursor.execute_calls
        self.assertTrue(sql.strip().startswith('SELECT') and 'FROM lora_metadata' in sql)
        self.assertEqual(params, ([1101], [1101], [12], [12]))

    def test_preset_loras_are_sanitised_and_capped(self):
        regions = [region(loras=[lora(id=11, version_id=1101, name='Amy Rose', version='v2', strength=9,
                                      file_path='C:/evil.safetensors', base_model='Illustrious'),
                                 'junk', lora(name='no id'), lora(id='x'), lora(version_id=1201, name='n' * 300),
                                 lora(id=17)]),
                   region(id='b')]
        stored = rp.sanitize_preset_regions(regions)
        self.assertEqual(stored[0]['loras'], [
            {'id': 11, 'version_id': 1101, 'name': 'Amy Rose', 'version': 'v2', 'strength': 1.5},
            {'id': None, 'version_id': 1201, 'name': 'n' * 200, 'version': '', 'strength': .8}])
        self.assertNotIn('loras', stored[1])                     # regions without LoRAs are stored as before
        regions_back, _ = rp.read_stored_preset(json.loads(json.dumps(stored)))
        self.assertEqual(regions_back, stored)                     # round trip

class PresetSanitiserTests(unittest.TestCase):
    def test_caps_defaults_and_settings_round_trip(self):
        regions = [dict(region(prompt='p' * 5000, name='n' * 80, id='i' * 50, feather=500, width=float('nan'),
                               x=.9), strength=None, inherit_base_prompt=None)] + [region()] * 10
        stored = rp.sanitize_preset_regions(regions, rp.sanitize_preset_settings(2, 'Soft', True))
        self.assertEqual(len(stored), 8)
        first = stored[0]
        self.assertEqual((len(first['prompt']), len(first['name']), len(first['id']), first['feather']), (4000, 60, 40, 160))
        self.assertEqual((first['width'], first['x'], first['inherit_base_prompt'], first['strength']), (.25, .75, True, 1.0))
        regions_back, settings = rp.read_stored_preset(json.loads(json.dumps(stored)))
        self.assertEqual(settings, {'version': 2, 'separation': 'soft', 'layout_hints': True})
        self.assertNotIn(rp.PRESET_SETTINGS_KEY, regions_back[0])

    def test_old_rows_are_upgraded_on_read(self):
        old = [{'id': '1', 'prompt': 'a', 'x': 0, 'y': 0, 'width': .5, 'height': .5, 'denoise_strength': .5,
                'feather': 2, 'opacity': 1, 'inherit_base_prompt': False}, 'junk']
        regions, settings = rp.read_stored_preset(old)
        self.assertEqual(settings, {})
        self.assertEqual(len(regions), 1)
        self.assertEqual((regions[0]['strength'], regions[0]['feather'], regions[0]['inherit_base_prompt']), (.5, 2, False))
        self.assertEqual(rp.read_stored_preset(None), ([], {}))


class _ArtistCursor(_FakeCursor):
    """Fake cursor that also answers promptFilter's excluded_artist query."""

    def __init__(self, fetchone_results=None, artists=()):
        super().__init__(fetchone_results)
        self.artists = [(artist,) for artist in artists]

    async def fetchall(self):
        return list(self.artists)


class SubmitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.catalog = AsyncMock(return_value=CATALOG)
        for name, mock in [('get_generation_models', self.catalog),
                           ('replace_request_image_with_original_by_hash', AsyncMock(return_value=None)),
                           ('record_attributed_job', AsyncMock(return_value=None)),
                           ('_load_dynamic_prompt_assets',
                            AsyncMock(return_value=backend._fallback_dynamic_prompt_assets()))]:
            patcher = patch.object(backend, name, mock)
            patcher.start(); self.addCleanup(patcher.stop)

    def job(self, **changes):
        return backend.JobData(**(dict(model='novaMobianXL_v20', job_type='txt2img', prompt='a blue hedgehog on a beach',
                                       width=832, height=1216, seed=1, steps=20, guidance_scale=4, batch_size=4,
                                       scheduler=7, negative_prompt='blurry', queue_type='free') | changes))

    async def submit(self, job, artists=(), cursor=None, user=None):
        cursor = cursor or _ArtistCursor([('job-id',)], artists)
        with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cursor))):
            response = await backend.submit_job(job, BackgroundTasks(), user or {'user_id': OWNER, 'credits': 0})
        insert = next(params for sql, params in cursor.execute_calls if 'INSERT INTO generation_queue' in sql)
        control = insert[CONTROL]
        stored = json.loads(control[len(REGIONAL_PREFIX):]) if control else None
        return json.loads(response.body), insert, stored

    async def refused(self, job, artists=()):
        cursor = _ArtistCursor([], artists)
        with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cursor))), \
             self.assertRaises(HTTPException) as error:
            await backend.submit_job(job, BackgroundTasks(), {'user_id': OWNER, 'credits': 500})
        self.assertEqual(error.exception.status_code, 400)
        self.assertFalse(any('INSERT INTO generation_queue' in sql or 'deduct_credits' in sql
                             for sql, _ in cursor.execute_calls))
        return error.exception.detail

    # -- structure, support, response -------------------------------------------------------------------------

    async def test_version_one_request_is_stored_as_canonical_version_two(self):
        answer, _, stored = await self.submit(self.job(regional_prompting=v1(region(), region(id='b', prompt=' '))))
        self.assertEqual((stored['version'], len(stored['regions']), stored['regions'][0]['opacity']), (2, 1, 1.0))
        self.assertEqual(answer['regional'], {'applied': True, 'regions': 1, 'removed_empty': 1})

    async def test_http_refusal_is_a_plain_400_the_site_can_show(self):
        body = json.dumps(dict(model='novaMobianXL_v20', job_type='txt2img', prompt='a fox', width=832, height=1216,
                               seed=1, steps=20, guidance_scale=4, batch_size=4, scheduler=7, negative_prompt='',
                               queue_type='free', regional_prompting=v1(*[region()] * 9))).encode()
        scope = {'type': 'http', 'asgi': {'version': '3.0'}, 'http_version': '1.1', 'method': 'POST', 'scheme': 'http',
                 'path': '/submit_job/', 'raw_path': b'/submit_job/', 'query_string': b'', 'root_path': '',
                 'headers': [(b'host', b'testserver'), (b'content-type', b'application/json'),
                             (b'content-length', str(len(body)).encode())],
                 'client': ('127.0.0.1', 50000), 'server': ('testserver', 80)}
        messages, sent = iter([{'type': 'http.request', 'body': body, 'more_body': False}]), []

        async def receive():
            return next(messages, {'type': 'http.disconnect'})

        async def send(message):
            sent.append(message)

        cursor = _ArtistCursor([('job-id',)])
        with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cursor))):
            await backend.app(scope, receive, send)
        status = next(m['status'] for m in sent if m['type'] == 'http.response.start')
        answer = json.loads(b''.join(m.get('body', b'') for m in sent if m['type'] == 'http.response.body'))
        self.assertEqual((status, answer), (400, {'detail': 'Use at most 8 regions (this request has 9).'}))
        self.assertEqual(cursor.execute_calls, [])

    async def test_requests_without_regions_keep_their_old_response(self):
        answer, insert, _ = await self.submit(self.job())
        self.assertNotIn('regional', answer)
        self.assertIsNone(insert[CONTROL])

    async def test_malformed_payloads_never_reach_the_queue(self):
        for raw in [v1(*[region(prompt=f'thing {i}') for i in range(5000)]), v1(region(feather='abc')),
                    v1(region(x='left')), v1('just a string', 5), {'enabled': True, 'regions': 'oops'},
                    v1(region(width=float('nan')))]:
            with self.subTest(raw=str(raw)[:60]):
                await self.refused(self.job(regional_prompting=raw))

    async def test_unsupported_model_drops_the_payload_unread(self):
        for raw in [v1(*[region()] * 20), v1(region(feather='abc'))]:
            answer, insert, _ = await self.submit(self.job(model='sonicDiffusionV4', width=512, height=768,
                                                           regional_prompting=raw))
            self.assertIsNone(insert[CONTROL])
            self.assertEqual(answer['regional'], {'applied': False, 'regions': 0, 'removed_empty': 0,
                                                  'reason': 'model_not_supported'})
        answer, insert, _ = await self.submit(self.job(model='sonicDiffusionV4', width=512, height=768,
                                                       control_image=REGIONAL_PREFIX + json.dumps(v1(region()))))
        self.assertIsNone(insert[CONTROL])

    async def test_all_regions_empty_disables_the_payload(self):
        answer, insert, _ = await self.submit(self.job(regional_prompting=v2(region(prompt=''), region(prompt='  '))))
        self.assertIsNone(insert[CONTROL])
        self.assertEqual(answer['regional'], {'applied': False, 'regions': 0, 'removed_empty': 2, 'reason': 'no_regions'})

    async def test_legacy_prefixed_control_image_is_validated_and_rewritten(self):
        _, _, stored = await self.submit(self.job(control_image=REGIONAL_PREFIX + json.dumps(v1(region(feather=None)))))
        self.assertEqual((stored['version'], stored['regions'][0]['feather']), (2, 6))
        detail = await self.refused(self.job(control_image=REGIONAL_PREFIX + json.dumps(v1(region(x=2)))))
        self.assertEqual(detail, 'Region 1: x must be between 0 and 1.')

    # -- Kroma ------------------------------------------------------------------------------------------------

    def kroma(self, **changes):
        return self.job(**(dict(model='Kroma-Krea2', guidance_scale=1, negative_prompt='', width=832, height=1248) | changes))

    async def test_kroma_validates_the_payload_that_is_queued(self):
        # The old bug: a disabled control_image was validated while 12 bad regions were queued.
        detail = await self.refused(self.kroma(control_image=REGIONAL_PREFIX + json.dumps({'enabled': False}),
                                               regional_prompting=v1(*[region(feather='abc')] * 12)))
        self.assertEqual(detail, 'Use at most 8 regions (this request has 12).')
        detail = await self.refused(self.kroma(control_image=REGIONAL_PREFIX + json.dumps(v1(region(width=.02))),
                                               regional_prompting={'enabled': False, 'regions': []}))
        self.assertEqual(detail, 'Region 1: width must be between 0.03 and 1.')
        _, _, stored = await self.submit(self.kroma(regional_prompting=v1(region(feather=None))))
        self.assertEqual(stored['regions'][0]['feather'], 32)
        # What the site's editor allows is queued in the range Kroma's (version-1) worker accepts.
        answer, _, stored = await self.submit(self.kroma(regional_prompting=v2(region(width=.03, feather=160))))
        self.assertEqual((stored['regions'][0]['width'], stored['regions'][0]['feather']), (.05, 96))
        self.assertTrue(answer['regional']['applied'])

    async def test_kroma_still_refuses_image_control_images(self):
        detail = await self.refused(self.kroma(control_image='data:image/png;base64,AAAA'))
        self.assertEqual(detail, 'Use the reference image field for image inputs.')

    # -- prompt policy on regions (SPEC 4.2) -------------------------------------------------------------------

    async def test_region_prompts_get_the_artist_filter_and_the_character_rule(self):
        answer, insert, stored = await self.submit(
            self.job(prompt='two friends at the beach', negative_prompt='lowres',
                     regional_prompting=v2(region(prompt='Cream the Rabbit, nude, blush, by BannedArtist, smiling',
                                                  negative_prompt='nsfw'),
                                           region(id='b', prompt='by bannedartist, 1boy, beach towel'))),
            artists=['bannedartist'])
        first, second = stored['regions']
        self.assertNotIn('nude', first['prompt'])
        self.assertNotIn('bannedartist', first['prompt'].lower())
        self.assertNotIn('blush', first['prompt'])
        self.assertEqual(second['prompt'], 'by , 1boy, beach towel')          # rest of the prompt kept
        # A character named only in a region still triggers the safety negative on the main negative.
        self.assertTrue(insert[NEGATIVE].startswith(SAFETY_NEGATIVE))
        self.assertTrue(insert[NEGATIVE].endswith('lowres'))
        # Region negatives get the main negative's fortification, never a replacement.
        self.assertEqual(first['negative_prompt'], 'nipples, pussy, breasts, nsfw')
        self.assertEqual(answer['regional']['regions'], 2)

    async def test_main_prompt_artist_filter_keeps_the_rest_of_the_prompt(self):
        _, insert, _ = await self.submit(self.job(prompt='by BannedArtist, 1girl, smile'), artists=['bannedartist'])
        self.assertEqual(insert[PROMPT], 'by , 1girl, smile')

    async def test_a_region_negative_at_the_limit_is_not_pushed_over_it(self):
        # fortify_default_negative adds 24 characters; that must not turn an accepted negative into a 400.
        negative = 'nsfw, ' + 'x' * 3990
        _, _, stored = await self.submit(self.job(regional_prompting=v2(region(negative_prompt=negative))))
        self.assertEqual(stored['regions'][0]['negative_prompt'], negative)
        _, _, stored = await self.submit(self.kroma(regional_prompting=v2(region(negative_prompt=negative))))
        self.assertEqual(stored['regions'][0]['negative_prompt'], negative)

    def test_artist_filter_scales_to_a_long_list(self):
        artists = [f'zz{i}qq' for i in range(3000)] + ['BannedArtist']
        started = time.perf_counter()
        for _ in range(9):          # main prompt + eight regions
            result = backend._remove_excluded_artists('by bannedARTIST, 1girl, smile, zz12qq', artists)
        self.assertEqual(result, 'by , 1girl, smile, ')
        self.assertLess(time.perf_counter() - started, .5)

    async def test_a_region_emptied_by_the_filter_is_removed(self):
        answer, _, stored = await self.submit(
            self.job(regional_prompting=v2(region(prompt='bannedartist'), region(id='b', prompt='a cat'))),
            artists=['bannedartist'])
        self.assertEqual([r['id'] for r in stored['regions']], ['b'])
        self.assertEqual(answer['regional']['removed_empty'], 1)

    async def test_plain_jobs_are_unchanged_by_the_filter(self):
        _, insert, _ = await self.submit(self.job(prompt='Sonic, Running, Green Hill', negative_prompt='blurry'))
        self.assertEqual((insert[PROMPT], insert[NEGATIVE]), ('Sonic, Running, Green Hill', 'blurry'))

    # -- dynamic prompts (SPEC 4.3) ----------------------------------------------------------------------------

    async def test_main_dynamic_prompt_leaves_plain_region_tags_alone(self):
        tags = '1girl, blue_eyes_open, long_hair_ornament, looking_at_viewer'
        long_plain = 'y ' * 1700
        answer, insert, stored = await self.submit(self.job(
            prompt='a {red|blue} vase', dynamic_prompting={'enabled': True, 'expansion_seed': 7},
            regional_prompting=v2(region(prompt=tags), region(id='b', prompt=long_plain))))
        self.assertIn(insert[PROMPT], ['a red vase', 'a blue vase'])
        self.assertEqual(stored['regions'][0]['prompt'], tags)
        self.assertEqual(stored['regions'][1]['prompt'], long_plain.strip())
        self.assertNotIn('expanded_regions', answer['regional'])

    async def test_region_dynamic_syntax_is_expanded_without_main_dynamic_syntax(self):
        answer, insert, stored = await self.submit(self.job(
            prompt='two characters',
            regional_prompting=v2(region(prompt='a {red|blue} hat, blue_eyes, _mobian/quality_'),
                                  region(id='b', prompt='a green scarf'))))
        expanded = stored['regions'][0]['prompt']
        self.assertRegex(expanded, r'^a (red|blue) hat, blue_eyes, ')
        self.assertNotIn('_mobian/quality_', expanded)
        self.assertEqual(stored['regions'][1]['prompt'], 'a green scarf')
        self.assertEqual(insert[PROMPT], 'two characters')
        self.assertEqual(answer['regional']['expanded_regions'],
                         [{'id': 'r', 'prompt': expanded, 'negative_prompt': ''}])
        # Same seed, same expansion.
        _, _, again = await self.submit(self.job(
            prompt='two characters',
            regional_prompting=v2(region(prompt='a {red|blue} hat, blue_eyes, _mobian/quality_'),
                                  region(id='b', prompt='a green scarf'))))
        self.assertEqual(again['regions'][0]['prompt'], expanded)

    async def test_region_expansion_follows_the_job_seed_when_the_main_prompt_is_plain(self):
        # A stale expansion_seed in the site's dynamic settings must not pin every job's regions to one variant.
        template = '{a|b|c|d|e|f|g|h|i|j|k|l|m|n|o|p} hat'
        seen = set()
        for seed in range(1, 9):
            _, _, stored = await self.submit(self.job(seed=seed, dynamic_prompting={'enabled': False, 'expansion_seed': 7},
                                                      regional_prompting=v2(region(prompt=template))))
            seen.add(stored['regions'][0]['prompt'])
        self.assertGreater(len(seen), 1)
        # With a dynamic main prompt, regions stay paired with its expansion seed (as before).
        prompts = set()
        for seed in (1, 2):
            _, _, stored = await self.submit(self.job(seed=seed, prompt='a {red|blue} vase',
                                                      dynamic_prompting={'enabled': True, 'expansion_seed': 7},
                                                      regional_prompting=v2(region(prompt=template))))
            prompts.add(stored['regions'][0]['prompt'])
        self.assertEqual(len(prompts), 1)

    async def test_legacy_control_image_regions_are_expanded_too(self):
        _, _, stored = await self.submit(self.job(
            control_image=REGIONAL_PREFIX + json.dumps(v1(region(prompt='a {green|gold} hat')))))
        self.assertIn(stored['regions'][0]['prompt'], ['a green hat', 'a gold hat'])

    async def test_dynamic_syntax_errors_are_400_not_500(self):
        detail = await self.refused(self.job(regional_prompting=v2(region(prompt='a {red|blue} hat {'))))
        self.assertTrue(detail.startswith('Region 1 prompt: Dynamic prompt syntax error'), detail)
        detail = await self.refused(self.job(regional_prompting=v2(region(negative_prompt='{a|b} __no_such_template__'))))
        self.assertEqual(detail, 'Region 1 negative prompt: Unknown template token: __no_such_template__')
        detail = await self.refused(self.job(prompt='a {red|blue} vase {',
                                             dynamic_prompting={'enabled': True, 'expansion_seed': 7}))
        self.assertTrue(detail.startswith('Dynamic prompt syntax error'), detail)
        # An undefined variable (dynamicprompts raises KeyError) is a 400 naming the region, not a 500.
        detail = await self.refused(self.job(regional_prompting=v2(region(prompt='{red|blue} fox ${x}'))))
        self.assertTrue(detail.startswith('Region 1 prompt: This dynamic prompt uses a variable'), detail)
        # A stray brace without dynamic syntax is plain text, in the main prompt and in regions.
        _, _, stored = await self.submit(self.job(regional_prompting=v2(region(prompt='smile {unbalanced'))))
        self.assertEqual(stored['regions'][0]['prompt'], 'smile {unbalanced')

    async def test_region_expansion_limits_are_refused_before_charging(self):
        # A dynamic region is a template: the engine's 3,000-character template limit applies to it ...
        detail = await self.refused(self.job(regional_prompting=v2(region(prompt='{a|b} ' + 'w' * 3100))))
        self.assertEqual(detail, 'Region 1 prompt: Dynamic prompt templates are limited to 3000 characters.')
        # ... and the expanded text must still fit the regional limit.
        expansion = type('Expansion', (), {'expanded_prompt': 'y' * 4001, 'seed': 7, 'selected_preview_index': 0})()
        with patch.object(backend, 'expand_dynamic_prompt', return_value=expansion):
            detail = await self.refused(self.job(regional_prompting=v2(region(prompt='a {red|blue} hat'))))
        self.assertEqual(detail, 'Regional prompts must be at most 4,000 characters after dynamic prompts are expanded.')


JOB_EXTRA = dict(id=22, version_id=2201, name='Extra', version='v1', file_path='loras/extra.safetensors', strength=1)
QUEUED_LORAS, QUEUED_CREDIT_COST = 23, 28    # positions in the queue insert


class RegionLoraSubmitTests(unittest.IsolatedAsyncioTestCase):
    """LoRAs per region through the real submit_job: catalog, queue and charge are fakes (no database)."""
    job = SubmitTests.job
    submit = SubmitTests.submit
    refused = SubmitTests.refused
    kroma = SubmitTests.kroma

    def setUp(self):
        SubmitTests.setUp(self)
        self.table = FakeLoraTable()
        patcher = patch.object(backend, 'fetch_region_lora_rows', self.table)
        patcher.start(); self.addCleanup(patcher.stop)

    async def test_region_loras_are_resolved_queued_and_counted(self):
        answer, insert, stored = await self.submit(self.job(regional_prompting=v2(
            region(loras=[lora(version_id=1101, name='Fake', version='x', file_path='C:/evil.safetensors', strength=.6)]),
            region(id='b', x=.5, prompt='a dark hedgehog', loras=[lora(id=12)]))))
        self.assertEqual(stored['regions'][0]['loras'], [{'id': 11, 'version_id': 1101, 'name': 'Amy Rose', 'version': 'v2',
                                                          'file_path': 'loras/amy_v2.safetensors', 'strength': .6}])
        self.assertEqual((stored['regions'][1]['loras'][0]['file_path'], stored['regions'][1]['loras'][0]['strength']),
                         ('loras/shadow.safetensors', .8))
        self.assertNotIn('evil', insert[CONTROL])
        self.assertIn(json.loads(insert[QUEUED_LORAS]), (None, []))           # job LoRAs are unchanged
        self.assertEqual(answer['regional'], {'applied': True, 'regions': 2, 'removed_empty': 0, 'region_loras': 2})

    async def test_unknown_fileless_retired_or_incompatible_loras_are_400s_naming_the_region(self):
        cases = [
            (self.job(regional_prompting=v2(region(loras=[lora(version_id=9999, name='Ghost')]))),
             'Region 1 LoRA: Ghost is not available any more. Choose another LoRA.'),
            # Region 1 is empty and removed; messages keep the request's numbering.
            (self.job(regional_prompting=v2(region(prompt=''), region(id='b', loras=[lora(id=14)]))),
             'Region 2 LoRA: No File is missing its file. Choose another LoRA.'),
            (self.job(regional_prompting=v2(region(), region(id='b', loras=[lora(version_id=1301)]))),
             'Region 2 LoRA: Pony Tails is made for Pony and does not work with nova (Illustrious).'),
            (self.job(regional_prompting=v2(region(loras=[lora(id=16)]))),
             'Region 1 LoRA: Retired is not available any more. Choose another LoRA.'),
            (self.job(model='novaAnimeAM_v40', regional_prompting=v2(region(loras=[lora(id=11)]))),
             'Region 1 LoRA: Amy Rose is made for Illustrious and does not work with nova (Anima).'),
        ]
        for job, message in cases:
            with self.subTest(message=message):
                self.assertEqual(await self.refused(job), message)
        _, _, stored = await self.submit(self.job(model='novaAnimeAM_v40',
                                                  regional_prompting=v2(region(loras=[lora(id=15)]))))
        self.assertEqual(stored['regions'][0]['loras'][0]['name'], 'Anima Cream')

    async def test_limits_per_region_per_job_and_in_total(self):
        detail = await self.refused(self.job(regional_prompting=v2(region(loras=[lora(id=11), lora(id=12), lora(id=17)]))))
        self.assertEqual(detail, 'Region 1: use at most 2 LoRAs per region (this one has 3).')
        # The existing per-image limit (3) counts job LoRAs and region-LoRA entries together.
        two_regions = v2(region(loras=[lora(id=11)]), region(id='b', x=.5, prompt='a dark hedgehog', loras=[lora(id=12)]))
        detail = await self.refused(self.job(loras=[JOB_STYLE, JOB_EXTRA], regional_prompting=two_regions))
        self.assertEqual(detail, 'Use at most 3 LoRAs per image in total: 2 for the whole image plus 2 in regions is 4.')
        answer, _, _ = await self.submit(self.job(loras=[JOB_STYLE], regional_prompting=two_regions))
        self.assertEqual(answer['regional']['region_loras'], 2)
        # With a higher model limit the 4-entry cap per job applies.
        self.catalog.return_value = [dict(SDXL, max_loras=6), ANIMA, SD15, KROMA_SETTINGS]
        five = v2(region(loras=[lora(id=11), lora(id=12)]), region(id='b', x=.5, prompt='a fox', loras=[lora(id=17), lora(id=18)]),
                  region(id='c', y=.5, prompt='a ring', loras=[lora(id=19)]))
        self.assertEqual(await self.refused(self.job(regional_prompting=five)),
                         'Use at most 4 region LoRAs per image (this request has 5).')
        four = v2(*five['regions'][:2])
        _, _, stored = await self.submit(self.job(loras=[JOB_STYLE, JOB_EXTRA], regional_prompting=four))
        self.assertEqual(sum(len(item['loras']) for item in stored['regions']), 4)

    async def test_region_copies_of_job_loras_are_dropped_before_the_limit_and_reported(self):
        answer, _, stored = await self.submit(self.job(
            loras=[JOB_AMY, JOB_STYLE], regional_prompting=v2(region(loras=[lora(version_id=1101), lora(id=12)]))))
        self.assertEqual([entry['name'] for entry in stored['regions'][0]['loras']], ['Shadow'])
        self.assertEqual(answer['regional']['region_loras'], 1)
        self.assertEqual(answer['regional']['region_lora_duplicates'], [
            {'region': 1, 'region_id': 'r', 'id': 11, 'version_id': 1101, 'name': 'Amy Rose', 'reason': 'job_lora'}])
        # A job LoRA known only by its row id still matches the catalog row the region names by version_id;
        # a repeat inside one region is dropped too.
        answer, _, stored = await self.submit(self.job(
            loras=[dict(id=12, name='Shadow', version='v1', file_path='loras/shadow.safetensors', strength=1)],
            regional_prompting=v2(region(loras=[lora(version_id=1201), lora(id=17)]),
                                  region(id='b', x=.5, prompt='a fox', loras=[lora(id=17)]))))
        self.assertEqual([[entry['name'] for entry in item['loras']] for item in stored['regions']], [['Knuckles'], ['Knuckles']])
        self.assertEqual([item['reason'] for item in answer['regional']['region_lora_duplicates']], ['job_lora'])
        answer, _, stored = await self.submit(self.job(regional_prompting=v2(region(loras=[lora(id=17), lora(version_id=1701)]))))
        self.assertEqual(len(stored['regions'][0]['loras']), 1)
        self.assertEqual(answer['regional']['region_lora_duplicates'][0]['reason'], 'repeated')

    async def test_krea_and_unsupported_models_drop_region_loras_with_a_note(self):
        answer, _, stored = await self.submit(self.kroma(regional_prompting=v2(region(loras=[lora(id=11), lora(id='junk')]))))
        self.assertEqual(stored['regions'][0]['loras'], [])
        self.assertEqual(answer['regional'], {'applied': True, 'regions': 1, 'removed_empty': 0, 'region_loras': 0,
                                              'region_loras_dropped': 'model_not_supported'})
        # Dropped unread: even a malformed list is no reason to refuse a Krea job.
        _, _, stored = await self.submit(self.kroma(regional_prompting=v2(region(loras='oops'))))
        self.assertEqual(stored['regions'][0]['loras'], [])
        answer, insert, _ = await self.submit(self.job(model='sonicDiffusionV4', width=512, height=768,
                                                       regional_prompting=v2(region(loras=[lora(id=11)]))))
        self.assertIsNone(insert[CONTROL])
        self.assertEqual(answer['regional'], {'applied': False, 'regions': 0, 'removed_empty': 0,
                                              'reason': 'model_not_supported', 'region_loras': 0,
                                              'region_loras_dropped': 'model_not_supported'})
        self.assertEqual(self.table.calls, [])

    async def test_the_charge_includes_region_loras(self):
        regions = v2(region(loras=[lora(id=11)]), region(id='b', x=.5, prompt='a dark hedgehog', loras=[lora(id=12)]))
        for job_type, expected in (('txt2img', 15 + 3 * 5), (backend.HIRES_JOB_TYPE, (15 + 3 * 5) * 4)):
            with self.subTest(job_type=job_type):
                cursor = _ArtistCursor([(True, 500 - expected, 'ok'), ('job-id',)])
                answer, insert, _ = await self.submit(
                    self.job(queue_type='priority', job_type=job_type, loras=[JOB_STYLE], regional_prompting=regions),
                    cursor=cursor, user={'user_id': OWNER, 'credits': 500})
                deductions = [params for sql, params in cursor.execute_calls if 'deduct_credits' in sql]
                self.assertEqual((answer['credits_used'], deductions[0][1], insert[QUEUED_CREDIT_COST]),
                                 (expected, expected, expected))
        # The balance check counts them too.
        cursor = _ArtistCursor([])
        with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cursor))), self.assertRaises(HTTPException) as error:
            await backend.submit_job(self.job(queue_type='priority', loras=[JOB_STYLE], regional_prompting=regions),
                                     BackgroundTasks(), {'user_id': OWNER, 'credits': 25})
        self.assertEqual(error.exception.status_code, 402)
        self.assertIn('You need 30 credits', error.exception.detail)

    async def test_loras_of_a_region_the_filter_removed_are_not_charged(self):
        cursor = _ArtistCursor([(True, 480, 'ok'), ('job-id',)], ['bannedartist'])
        answer, insert, stored = await self.submit(self.job(queue_type='priority', regional_prompting=v2(
            region(prompt='bannedartist', loras=[lora(id=11)]), region(id='b', prompt='a cat', loras=[lora(id=12)]))),
            cursor=cursor, user={'user_id': OWNER, 'credits': 500})
        self.assertEqual([item['id'] for item in stored['regions']], ['b'])
        self.assertEqual((answer['credits_used'], insert[QUEUED_CREDIT_COST], answer['regional']['region_loras']),
                         (15 + 5, 15 + 5, 1))

class ModelsEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def test_models_carry_the_regional_capability_object(self):
        with patch.object(backend, 'get_generation_models', AsyncMock(return_value=CATALOG)):
            catalog = await backend.get_generation_model_catalog(None)
        regional = {model['model_id']: model['regional'] for model in catalog['models']}
        self.assertEqual(regional['novaMobianXL_v20']['negative_prompts'], True)
        self.assertEqual(regional['novaMobianXL_v20']['layout_hints'], False)
        self.assertEqual(regional['novaAnimeAM_v40']['layout_hints'], False)
        self.assertEqual((regional['Kroma-Krea2']['negative_prompts'], regional['Kroma-Krea2']['layout_hints']),
                         (False, True))
        self.assertEqual(regional['sonicDiffusionV4']['supported'], False)
        self.assertTrue(all(model['regional']['max_regions'] in (0, 8) for model in catalog['models']))
        self.assertNotIn('regional', CATALOG[0])   # the shared catalog rows are not mutated

    async def test_models_say_which_models_take_loras_per_region(self):
        with patch.object(backend, 'get_generation_models', AsyncMock(return_value=CATALOG)):
            catalog = await backend.get_generation_model_catalog(None)
        regional = {model['model_id']: model['regional'] for model in catalog['models']}
        self.assertEqual({model_id: (item['region_loras'], item['max_region_loras']) for model_id, item in regional.items()},
                         {'novaMobianXL_v20': (True, 2), 'novaAnimeAM_v40': (True, 2), 'sonicDiffusionV4': (False, 0),
                          'Kroma-Krea2': (False, 0)})
        self.assertEqual(regional['novaMobianXL_v20']['max_total_loras'], 3)


class PresetEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def sync(self, presets):
        cursor = _FakeCursor()
        request = backend.RegionalPromptPresetsSyncRequest(presets=presets)
        with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(cursor))):
            result = await backend.sync_regional_prompt_presets(request, {'user_id': OWNER})
        inserts = [params for sql, params in cursor.execute_calls if 'INSERT INTO user_regional_prompt_presets' in sql]
        return result, inserts

    async def test_names_are_unique_ignoring_case_and_order_is_kept(self):
        item = lambda name, prompt, **extra: backend.RegionalPromptPresetItem(
            name=name, regions=[backend.RegionalPromptPresetRegionItem(id='a', prompt=prompt)], **extra)
        result, inserts = await self.sync([item('Duo', 'first'), item('Trio', 'x'), item('duo', 'last'), item('Solo', 'y')])
        self.assertEqual(result, {'success': True, 'synced_count': 3})
        self.assertEqual([params[2] for params in inserts], ['Trio', 'duo', 'Solo'])
        self.assertEqual(json.loads(inserts[1][3])[0]['prompt'], 'last')
        stamps = [params[4] for params in inserts]
        self.assertTrue(all(isinstance(stamp, datetime) for stamp in stamps))
        self.assertTrue(all(stamp.tzinfo is not None for stamp in stamps))  # timestamptz must not depend on the DB zone
        self.assertEqual(stamps, sorted(stamps, reverse=True))            # GET (newest first) returns this order
        self.assertEqual(len(set(stamps)), 3)

    async def test_sync_does_not_need_names_only_the_working_tree_imports(self):
        # Production's backend.py imports only datetime and timedelta from datetime; the patch once used
        # datetime.timezone, which only other undeployed work imported, and every preset save was a NameError there.
        saved = backend.__dict__.pop('timezone', None)
        try:
            item = backend.RegionalPromptPresetItem(name='p', regions=[backend.RegionalPromptPresetRegionItem(id='a', prompt='x')])
            result, inserts = await self.sync([item])
        finally:
            if saved is not None:
                backend.timezone = saved
        self.assertEqual(result, {'success': True, 'synced_count': 1})
        self.assertIsNotNone(inserts[0][4].tzinfo)

    async def test_v2_fields_are_kept_and_text_is_capped(self):
        region_item = backend.RegionalPromptPresetRegionItem(id='r1', name='Left', prompt='z' * 200_000, strength=.6,
                                                             feather=24.6, inherit_base_prompt=False, loras=[1])
        presets = [backend.RegionalPromptPresetItem(name=f'p{i}', regions=[region_item] * 40, version=2,
                                                    separation='strict', layout_hints=True) for i in range(3)]
        _, inserts = await self.sync(presets)
        stored = json.loads(inserts[0][3])
        self.assertEqual(len(stored), 8)
        self.assertEqual((stored[0]['name'], stored[0]['strength'], stored[0]['denoise_strength'], stored[0]['feather'],
                          stored[0]['inherit_base_prompt'], len(stored[0]['prompt'])), ('Left', .6, .6, 25, False, 4000))
        self.assertNotIn('loras', stored[0])
        self.assertEqual(stored[0][rp.PRESET_SETTINGS_KEY], {'version': 2, 'separation': 'strict', 'layout_hints': True})
        self.assertLess(sum(len(params[3]) for params in inserts), 3 * 8 * 4400)

    async def test_duplicate_client_ids_do_not_break_the_sync(self):
        same = '22222222-2222-4222-8222-222222222222'
        item = lambda name: backend.RegionalPromptPresetItem(
            id=same, name=name, regions=[backend.RegionalPromptPresetRegionItem(id='a', prompt='x')])
        _, inserts = await self.sync([item('one'), item('two')])
        self.assertEqual([str(params[0]) if params[0] else None for params in inserts], [same, None])

    async def test_fractional_feather_no_longer_fails_the_whole_sync(self):
        backend.RegionalPromptPresetRegionItem(id='a', prompt='x', feather=12.5)

    async def test_region_loras_survive_a_preset_sync_and_get(self):
        item = backend.RegionalPromptPresetItem(name='Duo', regions=[backend.RegionalPromptPresetRegionItem(
            id='a', prompt='amy rose', loras=[
                {'id': 11, 'version_id': 1101, 'name': 'Amy Rose', 'version': 'v2', 'strength': .7,
                 'file_path': 'C:/evil.safetensors'}, {'id': 12}, {'id': 17}])])
        _, inserts = await self.sync([item])
        stored = json.loads(inserts[0][3])
        self.assertEqual(stored[0]['loras'], [
            {'id': 11, 'version_id': 1101, 'name': 'Amy Rose', 'version': 'v2', 'strength': .7},
            {'id': 12, 'version_id': None, 'name': '', 'version': '', 'strength': .8}])

        class Cursor(_FakeCursor):
            async def fetchall(self):
                return [('33333333-3333-4333-8333-333333333333', 'Duo', stored, None)]

        with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(Cursor()))):
            presets = await backend.get_regional_prompt_presets({'user_id': OWNER})
        self.assertEqual(presets[0]['regions'][0]['loras'], stored[0]['loras'])

    async def test_get_returns_upgraded_regions_and_settings(self):
        stored = rp.sanitize_preset_regions([region()], {'version': 2, 'separation': 'soft'})

        class Cursor(_FakeCursor):
            async def fetchall(self):
                return [('33333333-3333-4333-8333-333333333333', 'Duo', stored, None),
                        ('44444444-4444-4444-8444-444444444444', 'Old', [{'id': '1', 'prompt': 'a', 'feather': 2}], None)]

        with patch.object(backend, 'db_pool', _FakePool(_FakeConnection(Cursor()))):
            presets = await backend.get_regional_prompt_presets({'user_id': OWNER})
        self.assertEqual((presets[0]['version'], presets[0]['separation']), (2, 'soft'))
        self.assertNotIn(rp.PRESET_SETTINGS_KEY, presets[0]['regions'][0])
        self.assertNotIn('version', presets[1])
        self.assertEqual((presets[1]['regions'][0]['strength'], presets[1]['regions'][0]['feather']), (1.0, 2))


if __name__ == '__main__':
    unittest.main()
