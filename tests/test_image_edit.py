import base64
import io
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException
from PIL import Image, ImageFilter
from image_edit import editing_allowed, require_editing_user, validate_request, assert_job_owner, IMAGE_EDIT_MODEL_ID, working_size
import image_edit


def image_data(size=(800, 600), color='blue'):
    buffer = io.BytesIO(); Image.new('RGB', size, color).save(buffer, 'PNG')
    return base64.b64encode(buffer.getvalue()).decode()


def request(**changes):
    values = dict(model=IMAGE_EDIT_MODEL_ID, job_type='instruction_edit', prompt='Make the jacket red.',
        image=image_data(), reference_images=[], mask_image=None, loras=[], regional_prompting=None,
        dynamic_prompting=None, color_inpaint=False, enable_upscale=False, negative_prompt='',
        guidance_scale=1, steps=4, batch_size=1, strength=None, width=1024, height=1024, seed=1,
        parent_image_uuid='original', root_image_uuid='original', character_id=None, character_look_id=None)
    return SimpleNamespace(**(values | changes))


class KleinContractTests(unittest.TestCase):
    def test_retired_models_reject_new_work_but_keep_owner_access_to_history(self):
        for model, steps in [('Qwen-Image-2.1', 40), ('FLUX.2-klein-9B', 4)]:
            with self.subTest(model=model), self.assertRaises(HTTPException) as error:
                validate_request(request(model=model, steps=steps))
            self.assertEqual(error.exception.status_code, 400)
            job = {'model': model, 'user_id': 'owner'}
            assert_job_owner(job, {'user_id': 'owner'})
            for user in (None, {'user_id': 'other'}, {'user_id': 'owner', 'is_banned': True}):
                with self.assertRaises(HTTPException): assert_job_owner(job, user)

    def test_all_signed_in_accounts_can_edit_without_evaluation_configuration(self):
        with patch.dict(os.environ, IMAGE_EDIT_EVAL_ENABLED='0', IMAGE_EDIT_EVAL_USER_IDS='old-tester'):
            self.assertTrue(editing_allowed({'user_id': 'ordinary-account'}))
            require_editing_user({'user_id': 'ordinary-account'})
        for user, code in ((None, 401), ({}, 401), ({'user_id':'user', 'is_banned':True}, 403)):
            self.assertFalse(editing_allowed(user))
            with self.assertRaises(HTTPException) as error: require_editing_user(user)
            self.assertEqual(error.exception.status_code, code)

    def test_editor_jobs_always_use_production_queue_and_lossless_output(self):
        job = request(is_dev_job=True, lossy_images=True)
        validate_request(job)
        self.assertFalse(job.is_dev_job)
        self.assertFalse(job.lossy_images)

    def test_references_cannot_change_the_target_canvas(self):
        job = request(reference_images=[image_data((256, 512)), image_data((512, 256))])
        context = validate_request(job)
        self.assertEqual((job.width, job.height), working_size(800, 600))
        self.assertEqual(context['reference_images'], job.reference_images)
        self.assertFalse(job.lossy_images)
        self.assertEqual(job.queue_type, 'free')

    def test_invalid_edit_never_falls_back_to_generation(self):
        for change in ({'image': None}, {'batch_size': 4}, {'reference_images': ['a'] * 3},
                       {'negative_prompt': 'bad'}, {'strength': .8}, {'steps': 25}, {'guidance_scale': 4},
                       {'loras': [{'name': 'old'}]}, {'job_type': 'img2img'}, {'seed': -1}, {'seed': 2147483648}):
            with self.subTest(change=change), self.assertRaises(HTTPException):
                validate_request(request(**change))

    def test_mask_must_be_nonempty_and_match_source(self):
        for mask in (image_data((800, 600), 'black'), image_data((64, 64), 'white')):
            with self.assertRaises(HTTPException): validate_request(request(mask_image=mask))
        validate_request(request(mask_image=image_data((800, 600), 'white')))

    def test_text_to_image_is_rejected_with_or_without_image_inputs(self):
        for source in (None, image_data()):
            with self.assertRaises(HTTPException) as error:
                validate_request(request(job_type='txt2img', image=source))
            self.assertEqual(error.exception.status_code, 400)

    def test_results_require_the_original_owner(self):
        job = {'model': IMAGE_EDIT_MODEL_ID, 'user_id': 'owner'}
        with patch.dict(os.environ, IMAGE_EDIT_EVAL_ENABLED='1', IMAGE_EDIT_EVAL_USER_IDS='owner,other'):
            assert_job_owner(job, {'user_id': 'owner'})
            with self.assertRaises(HTTPException) as error: assert_job_owner(job, {'user_id': 'other'})
            self.assertEqual(error.exception.status_code, 404)

H3 = 'MiniMax-H3-Image'
P_H3 = 'P-H3-Image'


class EvaluationEditorTests(unittest.TestCase):
    """An editor under evaluation exists only where IMAGE_EDIT_EVALUATION_MODELS names it."""

    def test_without_the_switch_it_is_refused_and_never_listed(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('IMAGE_EDIT_EVALUATION_MODELS', None)
            self.assertEqual(image_edit.evaluation_model_settings(), [])
            self.assertFalse(image_edit.is_available(H3))
            with self.assertRaises(ValueError):
                image_edit.model_settings(model_id=H3)
            with self.assertRaises(HTTPException) as error:
                validate_request(request(model=H3, steps=6))
            self.assertEqual(error.exception.status_code, 400)
        # Its jobs stay owner-scoped like every other editing model's.
        with self.assertRaises(HTTPException):
            assert_job_owner({'model': H3, 'user_id': 'owner'}, {'user_id': 'other'})

    def test_with_the_switch_it_is_listed_free_and_sent_to_the_test_queue(self):
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=f' {H3} , Unknown-Model '):
            (listed,) = image_edit.evaluation_model_settings()
            self.assertEqual((listed['model_id'], listed['default_steps'], listed['credit_cost'], listed['evaluation_only'],
                              listed['editor_only'], listed['supported_operations']), (H3, 6, 0, True, True, ['instruction_edit']))
            job = request(model=H3, steps=6, queue_type='priority', is_dev_job=False, image=image_data((1536, 1024)))
            context = validate_request(job)
            # Twice Klein's working size on each side, a multiple of 32, under the worker's 4.7 MP limit.
            self.assertEqual((job.width, job.height), (2496, 1664))
            self.assertEqual((job.is_dev_job, job.queue_type, context['steps'], context['model']), (True, 'free', 6, H3))
            self.assertLessEqual(job.width * job.height, 4_700_000)
            with self.assertRaises(HTTPException):
                validate_request(request(model=H3, steps=4))       # Klein's step count is not this editor's

    def test_the_switch_does_not_change_klein(self):
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=H3):
            job = request(queue_type='priority', is_dev_job=True)
            context = validate_request(job)
            self.assertEqual((job.width, job.height, job.is_dev_job, job.queue_type, context['steps']), (800, 608, False, 'priority', 4))
            klein = image_edit.model_settings(priority_credit_cost=20)
            self.assertEqual((klein['default_steps'], klein['credit_cost'], klein['evaluation_only']), (4, 20, False))

    def test_every_editor_size_fits_the_worker(self):
        for model in (H3, P_H3):
            for size in ((320, 416), (512, 512), (1024, 1024), (4000, 4000), (4096, 512), (300, 3000), (2048, 1152)):
                width, height = working_size(*size, model_id=model)
                with self.subTest(model=model, size=size):
                    self.assertEqual((width % 32, height % 32), (0, 0))
                    self.assertLessEqual(max(width, height), 4096)
                    self.assertLessEqual(width * height, 4_700_000)

    def test_each_named_editor_is_listed_with_its_own_steps(self):
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=f'{P_H3},{H3}'):
            listed = image_edit.evaluation_model_settings()
            self.assertEqual([(m['model_id'], m['default_steps'], m['supports_prompt_enhancer']) for m in listed],
                             [(H3, 6, True), (P_H3, 8, True)])
            job = request(model=P_H3, steps=8, image=image_data((1024, 1024)))
            context = validate_request(job)
            self.assertEqual((job.width, job.height, job.is_dev_job, context['steps']), (2048, 2048, True, 8))
            with self.assertRaises(HTTPException):
                validate_request(request(model=P_H3, steps=6))     # H3's step count is not P-H3's
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=H3):
            with self.assertRaises(HTTPException):
                validate_request(request(model=P_H3, steps=8))     # naming one editor does not switch on the other

    def test_a_rewrite_is_carried_only_by_an_editor_that_has_the_enhancer(self):
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=f'{H3},{P_H3}'):
            for model, steps in ((H3, 6), (P_H3, 8)):
                with self.subTest(model=model):
                    self.assertIs(validate_request(request(model=model, steps=steps, enhance_prompt=True))['enhance_prompt'], True)
                    for unasked in ({}, {'enhance_prompt': False}, {'enhance_prompt': None}):
                        self.assertNotIn('enhance_prompt', validate_request(request(model=model, steps=steps, **unasked)))
            # Klein has none: the choice is dropped and its editing inputs keep the keys they always had.
            context = validate_request(request(enhance_prompt=True))
            self.assertNotIn('enhance_prompt', context)
            self.assertFalse(image_edit.model_settings(priority_credit_cost=20)['supports_prompt_enhancer'])
            # What the result reports back, and what the site returns with a saved image, both carry the choice.
            reported = image_edit.provenance(validate_request(request(model=H3, steps=6, enhance_prompt=True)))
            self.assertTrue(image_edit.ImageEditProvenance(**reported).enhance_prompt)
            self.assertFalse(image_edit.ImageEditProvenance(**image_edit.provenance(context)).enhance_prompt)

    def test_a_replacement_preview_marks_one_listed_editor_and_turns_its_rewrite_on_by_default(self):
        def marks(model_id=None):
            listed = image_edit.model_settings(20) if model_id is None else image_edit.model_settings(model_id=model_id)
            return listed['replaces_site_editor'], listed['prompt_enhancer_default']
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=f'{H3},{P_H3}', IMAGE_EDIT_REPLACEMENT_PREVIEW=f' {H3} '):
            self.assertEqual(image_edit.replacement_preview_id(), H3)
            self.assertEqual((marks(H3), marks(P_H3), marks()), ((True, True), (False, False), (False, False)))
            # It is listed at the price it is to have after the switch (H3: 40, whatever Klein costs); the other test
            # editor is free.
            self.assertEqual([(m['model_id'], m['credit_cost']) for m in image_edit.evaluation_model_settings(20)], [(H3, 40), (P_H3, 0)])
            self.assertEqual([m['credit_cost'] for m in image_edit.evaluation_model_settings()], [40, 0])
            # Only the editor's presentation changes: a job's own price lookup still finds none, and whatever queue
            # was chosen the job is free, on the test queue. Klein still works.
            self.assertEqual(image_edit.model_settings(model_id=H3)['credit_cost'], 0)
            job = request(model=H3, steps=6, queue_type='priority', is_dev_job=False)
            self.assertNotIn('enhance_prompt', validate_request(job))       # the default is the editor's, not the API's
            self.assertEqual((job.is_dev_job, job.queue_type), (True, 'free'))
            validate_request(request())
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=f'{H3},{P_H3}'):
            os.environ.pop('IMAGE_EDIT_REPLACEMENT_PREVIEW', None)
            self.assertIsNone(image_edit.replacement_preview_id())
            self.assertEqual((marks(H3), marks()), ((False, False), (False, False)))
            self.assertEqual([m['credit_cost'] for m in image_edit.evaluation_model_settings(20)], [0, 0])   # no preview, no price
        # An editor without a price of its own is shown at Klein's.
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=f'{H3},{P_H3}', IMAGE_EDIT_REPLACEMENT_PREVIEW=P_H3):
            self.assertEqual([(m['model_id'], m['credit_cost']) for m in image_edit.evaluation_model_settings(20)], [(H3, 0), (P_H3, 20)])
            self.assertEqual(image_edit.model_settings(model_id=P_H3)['credit_cost'], 0)
        # Naming an editor that this backend does not list as under evaluation changes nothing.
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=P_H3, IMAGE_EDIT_REPLACEMENT_PREVIEW=H3):
            self.assertIsNone(image_edit.replacement_preview_id())
            self.assertEqual(marks(P_H3), (False, False))
        with patch.dict(os.environ, IMAGE_EDIT_REPLACEMENT_PREVIEW=H3):
            os.environ.pop('IMAGE_EDIT_EVALUATION_MODELS', None)
            self.assertIsNone(image_edit.replacement_preview_id())
            self.assertEqual(marks(), (False, False))


class EditorAbilityTests(unittest.TestCase):
    """What an editor can do beyond Klein's contract: more pictures, a chosen result shape. Klein's stays as it was."""

    def test_each_editor_takes_its_own_number_of_pictures(self):
        small = image_data((64, 64))
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=f'{H3},{P_H3}'):
            validate_request(request(model=H3, steps=6, reference_images=[small] * 3))
            for model, steps, count in ((H3, 6, 4), (P_H3, 8, 3), (IMAGE_EDIT_MODEL_ID, 4, 3)):
                with self.subTest(model=model), self.assertRaises(HTTPException) as error:
                    validate_request(request(model=model, steps=steps, reference_images=[small] * count))
                self.assertEqual(error.exception.status_code, 400)
            self.assertEqual(error.exception.detail, 'Use one main image and up to two references.')      # Klein's own words
            validate_request(request(model=P_H3, steps=8, reference_images=[small] * 2))
            listed = {m['model_id']: m for m in image_edit.evaluation_model_settings()}
            self.assertEqual([listed[H3][key] for key in ('max_reference_images', 'numbered_pictures', 'reference_short_edge')], [4, True, 1024])
            self.assertEqual([listed[P_H3][key] for key in ('max_reference_images', 'output_shapes', 'numbered_pictures', 'reference_short_edge')],
                             [3, [], False, 0])
            klein = image_edit.model_settings(priority_credit_cost=20)
            self.assertEqual([klein[key] for key in ('max_reference_images', 'output_shapes', 'numbered_pictures', 'reference_short_edge')],
                             [3, [], False, 0])
        self.assertEqual(image_edit.MAX_REFERENCES, 3)
        # A saved edit names as many reference pictures as any editor takes, and no more.
        image_edit.ImageEditProvenance(instruction='x', reference_image_uuids=['a', 'b', 'c'])
        with self.assertRaises(ValueError):
            image_edit.ImageEditProvenance(instruction='x', reference_image_uuids=['a', 'b', 'c', 'd'])

    def test_the_pictures_of_one_edit_stay_within_what_three_could_always_be(self):
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=H3), patch.object(image_edit, 'MAX_REQUEST_IMAGE_BYTES', 3000):
            small = image_data((64, 64))                      # about 300 characters of base64 each
            validate_request(request(model=H3, steps=6, image=small, reference_images=[small] * 3))
            with patch.object(image_edit, 'MAX_REQUEST_IMAGE_BYTES', 0), self.assertRaises(HTTPException) as error:
                validate_request(request(model=H3, steps=6, image=image_data((512, 512)), reference_images=[image_data((512, 512), 'red')] * 3))
            self.assertIn('24 MB', error.exception.detail)
        self.assertEqual(image_edit.MAX_REQUEST_IMAGE_BYTES, 3 * image_edit.MAX_IMAGE_BYTES)

    def test_a_chosen_shape_sets_the_result_size_for_an_editor_that_offers_shapes(self):
        sizes = {'1:1': (2048, 2048), '2:3': (1664, 2496), '3:2': (2496, 1664), '3:4': (1792, 2368), '4:3': (2368, 1792),
                 '9:16': (1536, 2752), '16:9': (2752, 1536), '21:9': (3136, 1344)}
        self.assertEqual(set(sizes), set(image_edit.OUTPUT_SHAPES))
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=f'{H3},{P_H3}'):
            self.assertEqual(image_edit.model_settings(model_id=H3)['output_shapes'], list(image_edit.OUTPUT_SHAPES))
            for shape, size in sizes.items():
                with self.subTest(shape=shape):
                    job = request(model=H3, steps=6, output_shape=shape)        # the picture itself is 800x600
                    context = validate_request(job)
                    self.assertEqual((job.width, job.height, context['output_shape'], context['width'], context['height']), (*size, shape, *size))
                    # within the worker's limits, and a size the editor gives back for itself when a result is edited again
                    self.assertTrue(job.width % 32 == 0 and job.height % 32 == 0 and max(size) <= 4096 and job.width * job.height <= 4_700_000)
                    self.assertEqual(working_size(*size, model_id=H3), size)
            # Without a choice the result has the first picture's shape, and the editing inputs have no new key.
            job = request(model=H3, steps=6)
            self.assertNotIn('output_shape', validate_request(job))
            self.assertEqual((job.width, job.height), working_size(800, 600, model_id=H3))
            for unasked in (None, ''):
                self.assertNotIn('output_shape', validate_request(request(model=H3, steps=6, output_shape=unasked)))
            # A shape the editor does not list, and a painted selection together with a shape, are refused.
            for change in ({'output_shape': '5:4'}, {'output_shape': 'wide'}, {'output_shape': 1.5},
                           {'output_shape': '16:9', 'mask_image': image_data((800, 600), 'white')}):
                with self.subTest(change=str(change)[:40]), self.assertRaises(HTTPException) as error:
                    validate_request(request(model=H3, steps=6, **change))
                self.assertEqual(error.exception.status_code, 400)
            validate_request(request(model=H3, steps=6, mask_image=image_data((800, 600), 'white')))     # a selection alone is as before
            # An editor without shapes drops the field like any field it does not know: Klein and P-H3 are unchanged.
            for model, steps in ((IMAGE_EDIT_MODEL_ID, 4), (P_H3, 8)):
                job = request(model=model, steps=steps, output_shape='16:9', mask_image=image_data((800, 600), 'white'))
                context = validate_request(job)
                self.assertNotIn('output_shape', context)
                self.assertEqual((job.width, job.height), working_size(800, 600, model_id=model))

    def test_the_chosen_shape_reaches_the_worker_and_not_the_saved_record(self):
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=H3):
            context = validate_request(request(model=H3, steps=6, output_shape='16:9', reference_image_uuids=['a', 'b', 'c'],
                                               reference_images=[image_data((64, 64))] * 3))
        self.assertEqual(context['output_shape'], '16:9')                   # what goes into the queue with the job
        reported = image_edit.provenance(context)
        self.assertNotIn('output_shape', reported)
        self.assertNotIn('reference_images', reported)
        saved = image_edit.ImageEditProvenance(**reported)                   # history sync and character looks accept it
        self.assertEqual((saved.width, saved.height, saved.reference_image_uuids), (2752, 1536, ['a', 'b', 'c']))


class ExtendTests(unittest.TestCase):
    """Widening image 1 to a chosen shape without touching it: the job carries the instruction and a flag for the worker."""

    def test_an_extension_needs_no_words_and_reaches_the_worker_not_the_saved_record(self):
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=f'{H3},{P_H3}'):
            job = request(model=H3, steps=6, prompt='', output_shape='16:9', extend_image=True)       # the picture is 800x600
            context = validate_request(job)
            self.assertEqual((job.prompt, context['instruction']), (image_edit.EXTEND_INSTRUCTION,) * 2)
            self.assertEqual((context['extend'], context['output_shape'], job.width, job.height), (True, '16:9', 2752, 1536))
            reported = image_edit.provenance(context)
            self.assertNotIn('extend', reported)
            image_edit.ImageEditProvenance(**reported)                      # the saved record has no key it does not know
            listed = {m['model_id']: m['supports_extend'] for m in image_edit.evaluation_model_settings()}
            self.assertEqual(listed, {H3: True, P_H3: False})
            self.assertFalse(image_edit.model_settings(priority_credit_cost=20)['supports_extend'])
            # Without the flag nothing changes: an edit with a shape still needs its instruction.
            self.assertNotIn('extend', validate_request(request(model=H3, steps=6, output_shape='16:9')))
            with self.assertRaises(HTTPException):
                validate_request(request(model=H3, steps=6, prompt='', output_shape='16:9'))

    def test_an_extension_is_to_a_wider_shape_of_image_1_alone(self):
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=H3):
            tall = image_data((600, 900))
            for shape in ('3:4', '1:1', '16:9'):                             # each wider than 2:3
                with self.subTest(shape=shape):
                    self.assertTrue(validate_request(request(model=H3, steps=6, image=tall, output_shape=shape, extend_image=True))['extend'])
            refused = {'no shape': dict(image=tall), 'the same shape': dict(image=tall, output_shape='2:3'),
                       'a taller shape': dict(image=tall, output_shape='9:16'), 'barely wider': dict(image=image_data((1000, 1470)), output_shape='2:3'),
                       'another picture': dict(image=tall, output_shape='16:9', reference_images=[image_data((64, 64))])}
            for name, change in refused.items():
                with self.subTest(name), self.assertRaises(HTTPException) as error:
                    validate_request(request(model=H3, steps=6, extend_image=True, **change))
                self.assertEqual(error.exception.status_code, 400)

    def test_an_editor_that_cannot_extend_drops_the_flag(self):
        with patch.dict(os.environ, IMAGE_EDIT_EVALUATION_MODELS=f'{H3},{P_H3}'):
            for model, steps in ((IMAGE_EDIT_MODEL_ID, 4), (P_H3, 8)):
                job = request(model=model, steps=steps, extend_image=True, output_shape='16:9')
                context = validate_request(job)
                self.assertNotIn('extend', context)
                self.assertEqual(job.prompt, 'Make the jacket red.')
                with self.assertRaises(HTTPException):                       # and an empty instruction is still refused
                    validate_request(request(model=model, steps=steps, prompt='', extend_image=True))


class UnmarkedSourceTests(unittest.TestCase):
    """An editing picture the site handed out is replaced by its stored copy without the site's mark, only when the
    two really are the same picture."""

    @staticmethod
    def picture(size=(640, 480)):
        image = Image.new('RGB', size)                                # like a picture: gradients and two soft-edged shapes
        image.putdata([(x * 255 // size[0], y * 255 // size[1], (x + y) * 255 // sum(size)) for y in range(size[1]) for x in range(size[0])])
        image.paste((40, 90, 160), (size[0] // 2, size[1] // 3, size[0] * 3 // 4, size[1] * 2 // 3))
        image.paste((230, 200, 60), (size[0] // 8, size[1] // 2, size[0] // 4, size[1] * 7 // 8))
        return image.filter(ImageFilter.GaussianBlur(3))

    @staticmethod
    def marked(image):                                               # a stand-in for the site's mark, top left
        box = (image.width // 50, image.height // 100, image.width // 3, image.height // 12)
        copy = image.copy()                                           # half-transparent, as the real mark is
        copy.paste(Image.blend(image.crop(box), Image.new('RGB', (box[2] - box[0], box[3] - box[1]), 'white'), 0.5), box)
        return copy

    @staticmethod
    def encoded(image, kind='PNG', prefix=''):
        buffer = io.BytesIO(); image.save(buffer, kind)
        return prefix + base64.b64encode(buffer.getvalue()).decode()

    def test_the_same_picture_is_recognised_with_or_without_the_mark_and_at_any_size(self):
        stored = self.picture()
        self.assertTrue(image_edit.same_picture(stored.copy(), stored))
        self.assertTrue(image_edit.same_picture(self.marked(stored), stored, self.marked))
        self.assertFalse(image_edit.same_picture(self.marked(stored), stored))             # not without knowing the mark
        self.assertTrue(image_edit.same_picture(self.marked(stored).resize((320, 240), Image.Resampling.LANCZOS), stored, self.marked))
        lossy = Image.open(io.BytesIO(base64.b64decode(self.encoded(self.marked(stored), 'JPEG'))))
        self.assertTrue(image_edit.same_picture(lossy, stored, self.marked))

    def test_an_edited_or_reshaped_copy_is_not_the_same_picture(self):
        stored = self.picture()
        edited = self.marked(stored)
        edited.paste((200, 30, 30), (300, 200, 330, 230))                 # a small local edit: 30x30 of 640x480
        self.assertFalse(image_edit.same_picture(edited, stored, self.marked))
        self.assertFalse(image_edit.same_picture(self.marked(stored).crop((0, 0, 480, 480)), stored, self.marked))
        self.assertFalse(image_edit.same_picture(Image.new('RGB', (640, 480), 'blue'), stored, self.marked))

    def test_the_stored_copy_takes_the_uploads_place_at_the_uploads_size(self):
        stored = self.picture()
        upload = self.encoded(self.marked(stored), prefix='data:image/png;base64,')
        other = self.encoded(Image.new('RGB', (640, 480), 'green'))
        copy = image_edit.unmarked_copy(upload, ['not a picture', other, self.encoded(stored)], self.marked)
        self.assertEqual(copy, 'data:image/png;base64,' + self.encoded(stored))             # the stored bytes themselves
        self.assertIsNone(image_edit.unmarked_copy(upload, [other], self.marked))
        # An edit of the stored picture can share its hash: the upload's own copy wins over the picture it was made from.
        before = stored.copy()                                      # differs faintly in a 6x6 patch: still "the same"
        before.paste(tuple(min(255, value + 40) for value in stored.getpixel((23, 403))), (20, 400, 26, 406))
        self.assertTrue(image_edit.same_picture(self.marked(stored), before, self.marked))
        self.assertEqual(image_edit.unmarked_copy(upload, [self.encoded(before), self.encoded(stored)], self.marked),
                         'data:image/png;base64,' + self.encoded(stored))
        self.assertIsNone(image_edit.unmarked_copy(upload, [], self.marked))
        small = self.encoded(self.marked(stored).resize((320, 240), Image.Resampling.LANCZOS))   # shrunk by the browser, no prefix
        resized = image_edit.unmarked_copy(small, [self.encoded(stored)], self.marked)
        with Image.open(io.BytesIO(base64.b64decode(resized))) as image:
            self.assertEqual(image.size, (320, 240))
        with patch.object(image_edit, 'MAX_IMAGE_BYTES', 100):
            with patch.object(image_edit, 'read_image', lambda value: self.marked(stored)):
                self.assertIsNone(image_edit.unmarked_copy(upload, [self.encoded(stored)], self.marked))   # too large to carry

    def test_only_the_editors_that_ask_for_it_use_stored_copies(self):
        self.assertEqual({model: image_edit.uses_unmarked_sources(model) for model in (H3, P_H3, IMAGE_EDIT_MODEL_ID, 'unknown')},
                         {H3: True, P_H3: True, IMAGE_EDIT_MODEL_ID: False, 'unknown': False})


class MarkRemovalTests(unittest.TestCase):
    """The site's mark is computed away from a picture that carries it exactly as the site draws it (the real mark:
    helper_functions), and from no other picture."""

    @staticmethod
    def picture(size=(832, 1216)):
        image = Image.new('RGB', size)
        image.putdata([(40 + x * 180 // size[0], 60 + y * 150 // size[1], 200 - (x + y) * 150 // sum(size)) for y in range(size[1]) for x in range(size[0])])
        return image

    @staticmethod
    def worst(a, b):
        return max(abs(x - y) for x, y in zip(a.convert('RGB').tobytes(), b.convert('RGB').tobytes()))

    def test_the_mark_comes_off_a_handed_out_picture_and_one_marked_twice(self):
        from helper_functions import _add_watermark_sync as stamp, _watermark_layer as layer
        for size in ((832, 1216), (2752, 1536), (320, 416)):
            with self.subTest(size=size):
                original = self.picture(size)
                once = stamp(original).convert('RGB')
                self.assertLessEqual(self.worst(image_edit.without_mark(once, layer), original), 2)
                twice = stamp(once).convert('RGB')                  # an edit of a marked picture, stamped again
                self.assertLessEqual(self.worst(image_edit.without_mark(twice, layer), original), 4)
        self.assertIsNone(image_edit.without_mark(self.picture(), layer))                    # no mark: nothing to do

    def test_a_lossy_copy_still_comes_clean(self):
        from helper_functions import _add_watermark_sync as stamp, _watermark_layer as layer
        original = self.picture()
        for kind, options in (('JPEG', dict(quality=90)), ('WEBP', dict(quality=95))):
            buffer = io.BytesIO(); stamp(original).convert('RGB').save(buffer, kind, **options)
            clean = image_edit.without_mark(Image.open(io.BytesIO(buffer.getvalue())), layer)
            self.assertIsNotNone(clean, kind)
            self.assertLess(abs(image_edit.mark_signal(np.asarray(clean, dtype=np.float32), np.asarray(layer(clean.size), dtype=np.float32))), image_edit.MARK_GONE)

    def test_a_mark_that_would_leave_traces_is_left_alone(self):
        from helper_functions import _add_watermark_sync as stamp, _watermark_layer as layer
        original = self.picture()
        marked = stamp(original).convert('RGB')
        shrunk = marked.resize((416, 608), Image.Resampling.BILINEAR)           # the mark no longer has its drawn size
        self.assertIsNone(image_edit.without_mark(shrunk, layer))
        self.assertIsNone(image_edit.without_mark(marked.crop((40, 0, 832, 1216)), layer))    # nor its place
        opaque = original.copy()                                                # a model redrew the mark at full strength
        solid = layer(original.size); solid.putalpha(solid.getchannel('A').point(lambda value: 255 if value else 0))
        opaque.paste(solid, (0, 0), solid)
        self.assertIsNone(image_edit.without_mark(opaque, layer))
        self.assertGreater(image_edit.mark_signal(np.asarray(marked, dtype=np.float32), np.asarray(layer(marked.size), dtype=np.float32)), image_edit.MARK_PRESENT)

    def test_the_cleaned_picture_takes_the_uploads_place(self):
        from helper_functions import _add_watermark_sync as stamp, _watermark_layer as layer
        original = self.picture((640, 480))
        buffer = io.BytesIO(); stamp(original).convert('RGB').save(buffer, 'PNG')
        upload = 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()
        copy = image_edit.demarked_copy(upload, layer)
        self.assertTrue(copy.startswith('data:image/png;base64,'))
        with Image.open(io.BytesIO(base64.b64decode(copy.split(',', 1)[1]))) as clean:
            self.assertEqual((clean.format, clean.size), ('PNG', (640, 480)))
            self.assertLessEqual(self.worst(clean, original), 2)
        self.assertIsNone(image_edit.demarked_copy(image_data((640, 480)), layer))           # a picture without the mark
        with patch.object(image_edit, 'MAX_IMAGE_BYTES', 100), patch.object(image_edit, 'read_image', lambda value: stamp(original).convert('RGB')):
            self.assertIsNone(image_edit.demarked_copy(upload, layer))                       # too large to carry


if __name__ == '__main__': unittest.main()
