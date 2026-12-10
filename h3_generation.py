"""MiniMax H3 Image in the site's model select: pictures from a prompt.

The same model as the site's editor (image_edit.H3_MODEL_ID), offered a second way and under its own id, so that
it is an ordinary generation model everywhere: its own row in generation_models (price, on/off, place in the
list), its own jobs in the queue, none of the editor's rules. The image worker that serves the editor claims
these jobs too and runs them on the same loaded model (generator_model_config.MODEL_ALIASES in the worker).

What a job is: a prompt, one of the site's three text-to-image sizes, a seed; optionally up to MAX_LORAS LoRAs
made for this model and regional prompts. Four pictures, six steps, CFG 1. No negative prompt, reference image
or upscale: the worker's H3 process takes none of them (mobians_h3_image_runner.validate_generation), so they are
refused or cleared here, before a charge.

LoRAs: the catalog's rows whose base_model is LORA_BASE_MODEL, which is Civitai's name for the model. The row in
generation_models carries the same base_model, and that is all the site's LoRA list, the request-a-LoRA dialog
and the downloader go by. hydrate_loras() takes a job's choice from the catalog alone, as Krea 2's does.

Regions: the shared rules (regional_payload, family "h3"). Like Krea 2 the model has no negative pass, so there
are no region negatives; and because nothing can be steered away by a negative, a job with a LoRA flagged as
depicting a minor gets the same two rules as Krea 2: adult terms are refused (content_policy.
refuse_minor_prompt_terms) and add_minor_prefix() puts the safety sentence in front of every prompt.
"""
import math

from fastapi import HTTPException

from regional_payload import payload_regions

MODEL_ID = 'MiniMax-H3-Image-T2I'
STEPS = 6
OUTPUTS = 4
MAX_LORAS = 3
LORA_BASE_MODEL = 'MiniMax H3 Image'
MAX_PROMPT_CHARS = 4000
# What an older page or a saved request may still send for the three shapes, and what is generated for it.
SIZES = {(512, 512): (1024, 1024), (512, 768): (832, 1248), (768, 512): (1248, 832),
         (1024, 1024): (1024, 1024), (832, 1248): (832, 1248), (1248, 832): (1248, 832)}


def capabilities():
    """What the catalog says about the model beside its row; the site's options follow these. Dynamic prompts
    (Prompt Ideas) stay: the API turns them into the one prompt a job carries before it is queued."""
    return dict(output_count=OUTPUTS, supported_operations=['txt2img'], supports_loras=True, max_loras=MAX_LORAS,
                supports_negative_prompt=False, supports_dynamic_prompting=True, fixed_cfg=1, default_steps=STEPS,
                supports_regional_prompting=True, supports_upscale=False)


def validate_request(job):
    """Refuses what the model cannot do and sets what is fixed. Safe to call again on the same job. The job's
    regions are checked by the shared rules before this runs (regional_payload.prepare_job_regional)."""
    if job.job_type != 'txt2img' or job.image or job.mask_image:
        raise HTTPException(400, 'MiniMax H3 Image makes pictures from a prompt here. To change a picture, use the editor.')
    if not job.prompt.strip() or len(job.prompt) > MAX_PROMPT_CHARS:
        raise HTTPException(400, 'Enter a prompt of 1–4000 characters.')
    if not 0 <= job.seed <= 2147483647:
        raise HTTPException(400, 'Invalid generation seed.')
    if job.batch_size != OUTPUTS:
        raise HTTPException(400, f'MiniMax H3 Image generates {OUTPUTS} images per request.')
    if len(job.loras or []) > MAX_LORAS:
        raise HTTPException(400, f'Choose up to {MAX_LORAS} MiniMax H3 Image LoRAs.')
    if (job.width, job.height) not in SIZES:
        raise HTTPException(400, 'Choose a supported image size for this model.')
    job.width, job.height = SIZES[(job.width, job.height)]
    job.negative_prompt = ''
    job.guidance_scale = 1
    job.steps = STEPS
    job.enable_upscale = False
    job.color_inpaint = None
    job.control_image = None        # regions travel in job.regional_prompting; the model takes no control image


async def hydrate_loras(loras, db_connection):
    """A job's LoRAs from the catalog alone: each must be an active row made for this model with a file. What
    the client sent beside the row's id and the strength is dropped."""
    if not loras:
        return []
    if not isinstance(loras, list) or len(loras) > MAX_LORAS:
        raise HTTPException(400, f'Choose up to {MAX_LORAS} MiniMax H3 Image LoRAs.')
    result, seen = [], set()
    async with db_connection('h3_generation.lora_validation') as conn:
        async with conn.cursor() as cur:
            for item in loras:
                try:
                    row_id = int(item['id']) if item.get('id') is not None else None
                    version_id = int(item['version_id']) if item.get('version_id') is not None else None
                    strength = float(item.get('strength', 1))
                except (AttributeError, TypeError, ValueError):
                    raise HTTPException(400, 'Invalid LoRA selection.')
                if (row_id is None and version_id is None) or not math.isfinite(strength) or not -2 <= strength <= 2:
                    raise HTTPException(400, 'Choose a catalog LoRA with strength between -2 and 2.')
                await cur.execute(
                    'SELECT id,version_id,name,version,base_model,file_path FROM lora_metadata '
                    'WHERE (%s::bigint IS NULL OR id=%s) AND (%s::bigint IS NULL OR version_id=%s) AND is_active=TRUE',
                    (row_id, row_id, version_id, version_id))
                row = await cur.fetchone()
                if not row or row[4] != LORA_BASE_MODEL or not row[5]:
                    raise HTTPException(400, 'This LoRA is unavailable or is not made for MiniMax H3 Image.')
                if row[0] in seen:
                    raise HTTPException(400, 'Choose each LoRA only once.')
                seen.add(row[0])
                result.append(dict(zip(['id', 'version_id', 'name', 'version', 'base_model', 'file_path'], row), strength=strength))
    return result


def add_minor_prefix(job, prefix, *, max_region):
    """With a LoRA flagged as depicting a minor, after the filter: the safety sentence goes in front of the main
    prompt and of every region's prompt, wherever the result still fits (it must not turn an accepted prompt into a
    refusal). Every region, because the worker gives a region its own prompt and nothing of the main one."""
    prompt = job.prompt or ''
    if not prompt.startswith(prefix) and len(prefix) + len(prompt) <= MAX_PROMPT_CHARS:
        job.prompt = prefix + prompt
    for region in payload_regions(getattr(job, 'regional_prompting', None)):
        text = str(region.get('prompt') or '')
        if not text.startswith(prefix) and len(prefix) + len(text) <= max_region:
            region['prompt'] = prefix + text
