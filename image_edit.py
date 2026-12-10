"""Instruction editing: which editor the site uses, what each editor takes, and ownership of editing jobs."""
from __future__ import annotations

import base64
import io
import math
import os
import warnings

import numpy as np
from fastapi import HTTPException
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, ConfigDict

IMAGE_EDIT_MODEL_ID = "FLUX.2-klein-4B"          # Klein: 4 steps, about 1 MP, one image to edit and two references
H3_MODEL_ID = "MiniMax-H3-Image"
# The editors the site can run for visitors, the preferred one first. The site's editor is the first of them whose
# row in generation_models is active (site_editor_id), so switching the site from Klein to H3 is turning H3's row
# on, and going back is turning it off again (ops/set_site_editor.py does either, and turns the other row the other
# way). Only the site's editor takes visitors' jobs: charged at its row's price, on the visitors' queue.
SITE_EDITORS = (H3_MODEL_ID, IMAGE_EDIT_MODEL_ID)
# What each editor other than Klein is and can do. One that is not the site's editor is an editor under evaluation:
# it exists only on a backend started with IMAGE_EDIT_EVALUATION_MODELS naming it (the development backend), where
# it is listed beside the site's editor, costs nothing, and its jobs go to the test queue, which only development
# workers read. Anywhere else it is refused like a retired model.
# size_scale multiplies Klein's working size on each side: the MiniMax H3 family is built for 4 MP, not 1 MP.
# prompt_enhancer: the job may ask (enhance_prompt) for its instruction to be rewritten first by the worker's
# prompt enhancer, a language model that sees the pictures. The choice travels in the job's editing inputs. For
# the site's editor the site offers it ticked.
# priority_price: what a priority edit costs when a development backend only shows this editor in the site editor's
# place (the replacement preview); as the site's editor it is charged its row's price. H3's 40 credits are the
# owner's decision of 2026-12-04 (Krea 2's price, because an H3 edit with the rewrite keeps a card about as long as
# a Krea 2 job) and are also the price in the row that migration 074 adds.
# What an editor can do beyond Klein's "one image to edit, two references, the source's own shape" (the worker's
# side of each is in mobians_h3_image_runner.EDITORS; measurements in the evaluation's REPORT.md, "The editor with H3"):
# max_references: pictures beside the first one (2 unless it says otherwise).
# output_shapes: result shapes a visitor may choose in place of the first picture's own shape.
# numbered_pictures: the site presents the pictures as one numbered set, not as "image to edit" and "references".
# reference_short_edge: the site shrinks pictures 2..N to this short edge before sending, as the worker does before
# the edit, so nothing larger is ever used.
# extend: the editor can widen image 1 to a chosen shape without touching it (the worker holds the picture in place
# while the model fills the new space on both sides; measured in REPORT.md, "Holding the original in place").
# unmarked_sources: a picture the site itself handed out is edited without the site's mark, so the model has no mark
# to copy or move (backend.use_unmarked_edit_pictures): from its stored copy, as img2img does, or, once the stored
# copy is gone, with the mark computed away (without_mark).
OUTPUT_SHAPES = ("1:1", "2:3", "3:2", "3:4", "4:3", "9:16", "16:9", "21:9")
EDITORS = {
    H3_MODEL_ID: dict(display_name="MiniMax H3 Image", steps=6, size_scale=2, prompt_enhancer=True, priority_price=40,
                      max_references=3, output_shapes=OUTPUT_SHAPES, numbered_pictures=True, reference_short_edge=1024,
                      extend=True, unmarked_sources=True),
    "P-H3-Image": dict(display_name="Pruna P-H3 Image", steps=8, size_scale=2, prompt_enhancer=True, unmarked_sources=True),
}
# Extending needs no words from the visitor: this is the instruction the job carries (the wording the measurements
# used). A shape counts as wider than the picture when it is wider by at least this factor; the editor uses the same.
EXTEND_INSTRUCTION = "Extend the picture to both sides, continuing the scene. Keep everything that is there unchanged."
EXTEND_MIN_WIDENING = 1.05
# Every editing model's id, in use or not: retired and evaluation ids remain recognized for history, provenance and
# ownership checks.
IMAGE_EDIT_MODEL_IDS = (IMAGE_EDIT_MODEL_ID, "FLUX.2-klein-9B", "Qwen-Image-2.1", *EDITORS)
MAX_IMAGE_BYTES = 8 * 1024 * 1024
KLEIN_REFERENCES = 2
# The most reference pictures any editor takes: the bound of a request's and a saved edit's lists.
MAX_REFERENCES = max(KLEIN_REFERENCES, *(editor.get('max_references', KLEIN_REFERENCES) for editor in EDITORS.values()))
# All pictures of one edit together: what Klein's three 8 MB pictures always could be, so that an editor taking
# more pictures does not make a request or a queue row larger than before.
MAX_REQUEST_IMAGE_BYTES = (1 + KLEIN_REFERENCES) * MAX_IMAGE_BYTES
# picture_difference: two pictures are compared as 256x256 copies in 16x16 blocks; for the same picture a block may
# differ by this much (of 255).
SAME_PICTURE_SIDE, SAME_PICTURE_BLOCK, SAME_PICTURE_BLOCK_LIMIT = 256, 16, 6.0
# without_mark: the site's mark counts as present from this signal on (measured 2026-12-05 on pictures the site had
# handed out: 120 to 131 with the mark, 187 and 201 marked twice, -8 to 5 without, 97 to 104 on a marked picture
# shrunk afterwards), is computed away at most this many times, and counts as gone below this signal (0 to 11 after
# a clean removal; 14 to 27 on a shrunk picture, 53 where a model had redrawn the mark: both leave traces).
MARK_PRESENT, MARK_PASSES, MARK_GONE = 112.0, 2, 12.5


class ImageEditProvenance(BaseModel):
    model_config = ConfigDict(extra='forbid')
    instruction: str = Field(max_length=8000)
    model: str = Field(default=IMAGE_EDIT_MODEL_ID, max_length=128)
    seed: int | None = Field(default=None, ge=0, le=2147483647)
    steps: int = Field(default=4, ge=1, le=100)
    guidance_scale: float = Field(default=1, ge=0, le=100)
    width: int | None = Field(default=None, ge=32, le=4096)
    height: int | None = Field(default=None, ge=32, le=4096)
    masked: bool = False
    enhance_prompt: bool = False    # the instruction was rewritten by the prompt enhancer first
    reference_image_uuids: list[str] = Field(default_factory=list, max_length=MAX_REFERENCES)
    parent_image_uuid: str | None = Field(default=None, max_length=120)
    root_image_uuid: str | None = Field(default=None, max_length=120)
    character_id: str | None = Field(default=None, max_length=120)
    character_look_id: str | None = Field(default=None, max_length=120)


def editing_allowed(user) -> bool:
    return isinstance(user, dict) and bool(user.get('user_id')) and not user.get('is_banned')


def require_editing_user(user):
    if not isinstance(user, dict) or not user.get('user_id'):
        raise HTTPException(401, 'Sign in to edit images with AI.')
    if user.get('is_banned'):
        raise HTTPException(403, 'Account is banned.')


def site_editor_id(active_model_ids) -> str | None:
    """The site's editor, given the ids of the models whose rows are active: the first of SITE_EDITORS among them.
    None: no editor's row is active, and editing is switched off."""
    active = set(active_model_ids)
    return next((model_id for model_id in SITE_EDITORS if model_id in active), None)


def evaluation_model_ids(site_editor: str | None = IMAGE_EDIT_MODEL_ID) -> list[str]:
    """The editors under evaluation on this backend: the ones the environment names, without the site's editor.
    None unless the environment names them."""
    named = {name.strip() for name in os.getenv('IMAGE_EDIT_EVALUATION_MODELS', '').split(',')}
    return [model_id for model_id in EDITORS if model_id in named and model_id != site_editor]


def replacement_preview_id(site_editor: str | None = IMAGE_EDIT_MODEL_ID) -> str | None:
    """The evaluation editor this backend shows as if it had replaced the site's editor, to try that before it is
    approved: the editor then offers only this model, presented as the site's editor (at its own priority_price, or
    the site editor's), with the rewrite of the instruction on unless the visitor turns it off.
    IMAGE_EDIT_REPLACEMENT_PREVIEW names it, and IMAGE_EDIT_EVALUATION_MODELS must list it too. Only the presentation
    changes: its jobs are free whichever queue was chosen and go to the test queue, and the site's editor stays in
    the catalog for everything else. Once the model is the site's editor itself, the setting does nothing."""
    named = os.getenv('IMAGE_EDIT_REPLACEMENT_PREVIEW', '').strip()
    return named if named in evaluation_model_ids(site_editor) else None


def is_available(model_id: str, site_editor: str | None = IMAGE_EDIT_MODEL_ID) -> bool:
    return (site_editor is not None and model_id == site_editor) or model_id in evaluation_model_ids(site_editor)


def model_settings(priority_credit_cost: int = 0, model_id: str = IMAGE_EDIT_MODEL_ID,
                   site_editor: str | None = IMAGE_EDIT_MODEL_ID):
    """An editing model's catalog entry: as the site's editor (`site_editor` names it) at the price it is handed,
    or as an editor under evaluation."""
    if not is_available(model_id, site_editor):
        raise ValueError('Unsupported editing model.')
    editor = EDITORS.get(model_id, {})
    evaluation = model_id != site_editor
    label = editor.get('display_name') or model_id.replace('FLUX.2-klein-', 'FLUX.2 klein ')
    replacement = evaluation and model_id == replacement_preview_id(site_editor)
    return dict(model_id=model_id, display_name=label, base_model=label,
                replaces_site_editor=replacement,
                # The rewrite starts ticked for the site's editor, and for an editor shown in its place.
                prompt_enhancer_default=bool(editor.get('prompt_enhancer')) and (replacement or not evaluation),
                # An evaluation editor is free. Shown in the site editor's place, its catalog entry displays the
                # price it is handed (evaluation_model_settings); a job's own price lookup hands it none.
                default_cfg=1, credit_cost=priority_credit_cost if replacement or not evaluation else 0, lora_credit_cost=0,
                supports_sdxl_resolution=True,
                supports_regional_prompting=False, supports_upscale=False, is_active=True,
                is_default=False, display_order=1000 if evaluation else 999, output_count=1,
                # the first picture included
                max_reference_images=1 + editor.get('max_references', KLEIN_REFERENCES),
                output_shapes=list(editor.get('output_shapes', ())),
                numbered_pictures=bool(editor.get('numbered_pictures')),
                reference_short_edge=editor.get('reference_short_edge', 0),
                supports_extend=bool(editor.get('extend')),
                supported_operations=["instruction_edit"], supports_loras=False,
                supports_negative_prompt=False, supports_strength=False, default_steps=editor.get('steps', 4),
                evaluation_only=evaluation, supports_prompt_enhancer=bool(editor.get('prompt_enhancer')),
                editor_only=True, requires_auth=True)


def evaluation_model_settings(site_editor_price: int = 0, site_editor: str | None = IMAGE_EDIT_MODEL_ID) -> list[dict]:
    """Catalog entries of the editors under evaluation. They have no price; the one shown in the site editor's place
    displays the price it is to have (its priority_price, else `site_editor_price`), which its jobs are not charged."""
    replacement = replacement_preview_id(site_editor)
    return [model_settings(EDITORS[model_id].get('priority_price', site_editor_price) if model_id == replacement else 0,
                           model_id, site_editor)
            for model_id in evaluation_model_ids(site_editor)]


def read_image(value: str) -> Image.Image:
    try:
        if len(value) > (MAX_IMAGE_BYTES * 4 // 3 + 100):
            raise ValueError("Choose an image smaller than 8 MB.")
        raw = base64.b64decode(value.split(",", 1)[-1], validate=True)
        if not raw or len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("Choose an image smaller than 8 MB.")
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as image:
                if image.format not in {"PNG", "JPEG", "WEBP"} or image.width * image.height > 16_000_000:
                    raise ValueError("Choose a PNG, JPEG, or WebP with at most 16 million pixels.")
                return ImageOps.exif_transpose(image).convert("RGB")
    except Exception as exc:
        raise HTTPException(400, "An editing image could not be read. Use a PNG, JPEG, or WebP smaller than 8 MB.") from exc


def picture_difference(upload: Image.Image, stored: Image.Image, stamp=None) -> float:
    """How far `upload` is from the stored picture as the site hands it out, with the site's mark (`stamp(stored)`)
    or without it: the largest difference of any 16x16 block of 256x256 copies, of 255. Infinite for another shape.

    Measured on the site's own pictures (2026-12-04): a handed-out copy differs from its stored picture by 0, by up
    to 3.4 after the browser shrank it or it was saved as JPEG; an edit differs from the picture it was made from
    by 10 or more."""
    if abs(upload.width * stored.height - stored.width * upload.height) > 0.02 * upload.width * stored.height:
        return math.inf                                          # another shape: cropped or padded

    def blocks(image):
        small = image.convert("RGB").resize((SAME_PICTURE_SIDE, SAME_PICTURE_SIDE), Image.Resampling.BOX)
        return np.asarray(small, dtype=np.int16)

    seen, cells = blocks(upload), SAME_PICTURE_SIDE // SAME_PICTURE_BLOCK
    return min(float(np.abs(seen - blocks(candidate)).mean(axis=2)
                     .reshape(cells, SAME_PICTURE_BLOCK, cells, SAME_PICTURE_BLOCK).mean(axis=(1, 3)).max())
               for candidate in ((stamp(stored),) if stamp else ()) + (stored,))


def same_picture(upload: Image.Image, stored: Image.Image, stamp=None) -> bool:
    """Whether `upload` is the stored picture as the site hands it out. A matching hash is not enough to swap a stored
    picture in for an upload: a picture and a lightly edited copy of it (another eye colour) can share a perceptual
    hash, and the edit must not be undone."""
    return picture_difference(upload, stored, stamp) <= SAME_PICTURE_BLOCK_LIMIT


def uses_unmarked_sources(model_id: str) -> bool:
    return bool(EDITORS.get(model_id, {}).get('unmarked_sources'))


def unmarked_copy(upload_value: str, stored_values: list[str], stamp=None) -> str | None:
    """The stored picture that `upload_value` is the handed-out copy of, ready to take its place in the request, or
    None. `stored_values` are the stored pictures whose hash matched; the closest one that is the same picture wins
    (an edit and the picture it was made from can both be among them).

    It comes back at the upload's own size: the working size and a painted selection were checked against the
    upload. A picture larger than a request may carry is not used."""
    upload = read_image(upload_value)
    best = (SAME_PICTURE_BLOCK_LIMIT, None, None)
    for value in stored_values:
        data = value.strip().strip('"').split(",", 1)[-1]
        try:
            with Image.open(io.BytesIO(base64.b64decode(data))) as image:
                stored = image.convert("RGB")
        except Exception:
            continue
        difference = picture_difference(upload, stored, stamp)
        if difference <= best[0] and (best[1] is None or difference < best[0]):
            best = (difference, stored, data)
    _, stored, data = best
    if stored is None:
        return None
    if stored.size != upload.size:
        buffer = io.BytesIO()
        stored.resize(upload.size, Image.Resampling.LANCZOS).save(buffer, "PNG")
        data = base64.b64encode(buffer.getvalue()).decode()
    if len(data) * 3 // 4 > MAX_IMAGE_BYTES:
        return None
    return (upload_value.split(",", 1)[0] + "," if "," in upload_value else "") + data


def mark_signal(pixels: np.ndarray, layer: np.ndarray) -> float:
    """How strongly the site's mark shows in `pixels`: their mean over the mark's white letters minus their mean over
    the letters' black outline. The mark is half-transparent, so with it this is about 127 (half of white against
    half of black) whatever is underneath, about 190 where a picture was marked twice, and about 0 without it."""
    solid = layer[..., 3] > 0.45 * 255
    letters, outline = solid & (layer[..., 0] > 200), solid & (layer[..., 0] < 50)
    grey = pixels.mean(axis=2)
    return float(grey[letters].mean() - grey[outline].mean()) if letters.any() and outline.any() else 0.0


def without_mark(picture: Image.Image, layer_for) -> Image.Image | None:
    """`picture` with the site's mark computed away, or None when the mark is not on it or does not come off cleanly.
    `layer_for(size)` draws the mark's own layer for a picture of that size (helper_functions._watermark_layer).

    The mark is laid over a picture half-transparent, at a place and size that follow from the picture's size, so
    where it is the picture underneath is `(seen - mark * alpha) / (1 - alpha)`. A picture that was edited and
    stamped again carries it twice and is taken through that twice. What is left must show no mark: where an
    editing model redrew the mark itself, the arithmetic leaves its outline, and such a picture is left as it is.
    Only a picture at the size it was handed out matches; one that was shrunk or cropped afterwards does not."""
    layer = layer_for(picture.size)
    box = layer.getbbox()
    if box is None:
        return None
    mark = np.asarray(layer.crop(box), dtype=np.float32)
    pixels = np.asarray(picture.convert("RGB").crop(box), dtype=np.float32)
    if not MARK_PRESENT <= mark_signal(pixels, mark):
        return None
    alpha = mark[..., 3:4] / 255.0
    for _ in range(MARK_PASSES):
        pixels = np.clip((pixels - mark[..., :3] * alpha) / (1.0 - alpha), 0, 255)
        if mark_signal(pixels, mark) < MARK_PRESENT:
            break
    if abs(mark_signal(pixels, mark)) > MARK_GONE:
        return None
    clean = picture.convert("RGB")
    clean.paste(Image.fromarray((pixels + 0.5).astype(np.uint8)), box[:2])
    return clean


def demarked_copy(upload_value: str, layer_for) -> str | None:
    """The upload with the site's mark computed away, as a PNG to take its place in the request, or None."""
    clean = without_mark(read_image(upload_value), layer_for)
    if clean is None:
        return None
    buffer = io.BytesIO()
    clean.save(buffer, "PNG")
    if buffer.tell() > MAX_IMAGE_BYTES:
        return None
    return (upload_value.split(",", 1)[0] + "," if "," in upload_value else "") + base64.b64encode(buffer.getvalue()).decode()


def working_size(width: int, height: int, model_id: str = IMAGE_EDIT_MODEL_ID):
    scale = min(1.0, math.sqrt(1024 * 1024 / (width * height)), 2048 / max(width, height))
    factor = EDITORS.get(model_id, {}).get('size_scale', 1)
    return max(32, round(width * scale / 32) * 32) * factor, max(32, round(height * scale / 32) * 32) * factor


def shape_size(shape: str, model_id: str):
    """The working size of a result in the chosen shape ("16:9"): the size working_size gives a large picture of
    that shape, about 4 MP for the H3 family. Each is a size working_size returns for itself, so editing a
    result again keeps it."""
    across, down = (int(part) for part in shape.split(':'))
    return working_size(across * 4096, down * 4096, model_id)


RETIRED_MESSAGE = 'This editing model is no longer in use. Refresh the page to use the current editor.'


def validate_request(job, site_editor: str | None = IMAGE_EDIT_MODEL_ID):
    """Checks an editing request and returns its editing inputs. `site_editor` is the site's editor (site_editor_id):
    its jobs are visitors' jobs. Any other editor this backend takes is one under evaluation: free, on the test queue."""
    if not is_available(job.model, site_editor):
        if site_editor is None and job.model in SITE_EDITORS:
            raise HTTPException(503, 'Image editing is switched off right now. Try again later.')
        raise HTTPException(400, RETIRED_MESSAGE)
    editor = EDITORS.get(job.model, {})                 # what the editor can do; Klein has no entry
    evaluation = job.model != site_editor
    if getattr(job, 'queue_type', None) not in {None, 'free', 'priority'}:
        raise HTTPException(400, 'Choose the free or priority queue.')
    if not isinstance(job.seed, int) or not 0 <= job.seed <= 2147483647:
        raise HTTPException(400, "Choose a whole-number seed between 0 and 2147483647.")
    if job.job_type != "instruction_edit":
        raise HTTPException(400, "This model edits images only. Choose a base image to edit.")
    # Extending image 1 to a wider shape: only an editor that can; for any other the field is dropped.
    extend = bool(getattr(job, 'extend_image', False)) and bool(editor.get('extend'))
    if extend:
        job.prompt = EXTEND_INSTRUCTION
    if job.batch_size != 1 or not job.prompt.strip() or len(job.prompt) > 8000:
        raise HTTPException(400, "Editing requires an instruction of 1–8000 characters and one output.")
    references = editor.get('max_references', KLEIN_REFERENCES)
    if len(job.reference_images) > references:
        raise HTTPException(400, "Use one main image and up to two references." if references == KLEIN_REFERENCES
                            else f"Use one picture and up to {references} more.")
    if sum(len(picture) for picture in (job.image or '', *job.reference_images)) * 3 // 4 > MAX_REQUEST_IMAGE_BYTES + 1024:
        raise HTTPException(400, "The pictures of one edit can be 24 MB together. Use smaller pictures.")
    # Another shape for the result than the first picture's. Only an editor that lists shapes takes one; for any
    # other editor the field is dropped, like every field it does not know.
    shapes = editor.get('output_shapes', ())
    shape = (getattr(job, 'output_shape', None) or None) if shapes else None        # nothing or "": the first picture's shape
    if shape is not None and shape not in shapes:
        raise HTTPException(400, "Choose one of the result shapes this editor offers.")
    if shape and job.mask_image:
        # The worker pastes the unselected pixels of image 1 back over the result, which needs the same shape.
        raise HTTPException(400, "A painted selection needs the result to keep the shape of image 1.")
    if extend and not shape:
        raise HTTPException(400, "Choose the shape to extend the picture to.")
    if extend and job.reference_images:
        raise HTTPException(400, "Extending uses image 1 only. Remove the other pictures first.")
    if (job.loras or job.regional_prompting or job.dynamic_prompting or job.color_inpaint
            or job.enable_upscale or getattr(job, 'control_image', None)):
        raise HTTPException(400, "These generation settings are not supported by this editor.")
    steps = editor.get('steps', 4)
    if job.negative_prompt.strip() or job.guidance_scale != 1 or job.steps != steps or job.strength is not None:
        raise HTTPException(400, f"This editor uses {steps} steps, CFG 1, and no denoise or negative prompt.")
    if not job.image:
        raise HTTPException(400, "Choose the image you want to edit.")
    source = read_image(job.image)
    if extend:
        across, down = (int(part) for part in shape.split(':'))
        if across * source.height < EXTEND_MIN_WIDENING * down * source.width:
            raise HTTPException(400, "A picture can be extended to a shape wider than it is. Choose a wider shape.")
    job.width, job.height = shape_size(shape, job.model) if shape else working_size(*source.size, model_id=job.model)
    for reference in job.reference_images:
        read_image(reference)
    if job.mask_image:
        mask = read_image(job.mask_image).convert("L")
        if mask.size != source.size or mask.getextrema()[1] == 0:
            raise HTTPException(400, "Paint a selection matching the main image before editing.")
    job.loras = []
    # An evaluation editor is free and has no priority lane.
    job.queue_type = 'free' if evaluation else getattr(job, 'queue_type', None) or 'free'
    job.fast_pass_code = None
    # Clients cannot route the site editor's work into the private test queue. Evaluation editors are the reverse:
    # only development workers serve them, so their jobs always go there, whatever the client sent.
    job.is_dev_job = evaluation
    job.lossy_images = False
    context = dict(model=job.model, seed=job.seed, steps=steps, guidance_scale=1,
                   width=job.width, height=job.height, masked=bool(job.mask_image),
                   reference_image_uuids=getattr(job, 'reference_image_uuids', []),
                   reference_images=job.reference_images, parent_image_uuid=job.parent_image_uuid,
                   root_image_uuid=job.root_image_uuid, instruction=job.prompt,
                   character_id=job.character_id, character_look_id=job.character_look_id)
    # Only an editor that has a prompt enhancer rewrites instructions. For any other editor the choice is dropped,
    # and the editing inputs stay exactly what they were before the enhancer existed.
    if editor.get('prompt_enhancer') and getattr(job, 'enhance_prompt', False):
        context['enhance_prompt'] = True
    # The chosen shape goes to the worker with the job (it words the instruction for it) and nowhere else.
    if shape:
        context['output_shape'] = shape
    if extend:
        context['extend'] = True
    return context


def assert_job_owner(job, user):
    if job and job.get("model") in IMAGE_EDIT_MODEL_IDS:
        require_editing_user(user)
        if str(job.get("user_id")) != str(user.get("user_id")):
            raise HTTPException(404, "Job not found")


def provenance(context):
    """What a finished edit reports and what is saved with it: the editing inputs without the reference pictures
    and without the chosen shape, which the result's own width and height already say, or that it was an extension,
    which its instruction says. The saved record comes back through history sync and character looks, where
    ImageEditProvenance refuses a key it does not know."""
    return {key: value for key, value in (context or {}).items() if key not in ("reference_images", "output_shape", "extend")}
