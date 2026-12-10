"""Kroma's public capabilities, bounded request cost, and catalog-only adapters."""
import math
import base64
import io
from PIL import Image, ImageOps
from fastapi import HTTPException
from regional_payload import (DEFAULT_FEATHER, RegionLimits, is_regional_control, normalize_regional_payload,
                              take_regional_input)

MODEL_ID='Kroma-Krea2'
# Kroma's regional limits. Requests get the shared ones (SPEC section 1: what the site's editor allows for every
# model); boxes under 5% are widened to 5% and edge blends over 96 px are cut to 96, because the version-1 Krea
# worker (krea2_features.regional_config) fails a job outside that range. Once every Krea worker runs version 2
# (regional_masks: 3% and 160 px), this can become the shared REGION_LIMITS.
REGION_LIMITS=RegionLimits(fit_min_size=.05,fit_max_feather=96)

def capabilities():
    return dict(output_count=4,supported_operations=['txt2img','img2img','inpainting','upscale','txt2img_upscale'],
                supports_loras=True,supports_negative_prompt=False,supports_dynamic_prompting=True,
                fixed_cfg=1,default_steps=8,max_loras=3,supports_regional_prompting=True,supports_upscale=True)

def image_info(value):
    try:
        if not isinstance(value,str) or len(value)>28_000_000:raise ValueError()
        data=base64.b64decode(value.split(',',1)[-1] if value.startswith('data:') else value,validate=True)
        if len(data)>20*1024**2:raise ValueError()
        with Image.open(io.BytesIO(data)) as image:
            if image.width*image.height>16_777_216:raise ValueError()
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            return ImageOps.exif_transpose(image).size, 'A' in image.getbands()
    except Exception:
        raise HTTPException(400,'Use a valid reference image or mask, up to 20 MiB and 16 megapixels.') from None

def validate_request(job, *, validate_images=True):
    if job.job_type not in capabilities()['supported_operations']:
        raise HTTPException(400,'Unknown Kroma generation operation.')
    if not job.prompt.strip() or len(job.prompt)>4000:raise HTTPException(400,'Enter a prompt of 1–4000 characters.')
    if len(job.negative_prompt or '')>4000:raise HTTPException(400,'Negative prompts must be at most 4000 characters.')
    # Site CFG 1 maps to guidance_scale=0 in the distilled Krea pipeline.
    # Normalize stale clients before billing and queueing, for every workflow.
    job.guidance_scale=1
    if not 0<=job.seed<=2147483647:raise HTTPException(400,'Invalid generation seed.')
    if job.batch_size!=4:raise HTTPException(400,'Kroma generates four images per request.')
    if len(job.loras or [])>3:raise HTTPException(400,'Choose up to three Krea 2 LoRAs.')
    sizes={(512,512):(1024,1024),(512,768):(832,1248),(768,512):(1248,832),
           (1024,1024):(1024,1024),(832,1248):(832,1248),(1248,832):(1248,832)}
    if (job.width,job.height) in sizes:
        job.width,job.height=sizes[(job.width,job.height)]
    if (min(job.width,job.height)<256 or max(job.width,job.height)>1536 or job.width%16 or job.height%16
            or job.width*job.height>(1536**2 if job.job_type=='upscale' else 1_100_000)):
        raise HTTPException(400,'Choose a supported image size for Kroma.')
    if job.job_type in ['img2img','inpainting','upscale']:
        if not job.image:raise HTTPException(400,'This operation requires a reference image.')
        if job.strength is None:job.strength=.7
        if not math.isfinite(job.strength) or not 0<=job.strength<=1:
            raise HTTPException(400,'Denoising strength must be between 0 and 1.')
        if validate_images:image_info(job.image)
    elif job.image:
        raise HTTPException(400,'Select image-to-image when using a reference image.')
    if job.job_type=='inpainting':
        if not job.mask_image:raise HTTPException(400,'Inpainting requires a mask.')
        if validate_images:
            _,alpha=image_info(job.mask_image)
            if job.color_inpaint and not alpha:raise HTTPException(400,'Color painting requires a mask with transparency.')
    elif job.color_inpaint:
        raise HTTPException(400,'Color painting requires an inpainting mask.')
    if job.enable_upscale and job.job_type!='txt2img_upscale':
        raise HTTPException(400,'Choose Enhanced Quality to generate and upscale.')
    if job.control_image and not is_regional_control(job.control_image):
        raise HTTPException(400,'Use the reference image field for image inputs.')
    # Validate exactly the payload that will be queued (an enabled regional_prompting wins over a prefixed
    # control_image) with the shared validator and Kroma's limits; the job keeps the canonical result.
    raw,present=take_regional_input(job)
    if present:
        job.regional_prompting=normalize_regional_payload(raw,limits=REGION_LIMITS,
                                                          default_feather=DEFAULT_FEATHER['krea']).payload
    job.steps=8

async def hydrate_loras(loras,db_connection):
    if not loras:return []
    if not isinstance(loras,list) or len(loras)>3:raise HTTPException(400,'Choose up to three Krea 2 LoRAs.')
    result=[];seen=set()
    async with db_connection('kroma.lora_validation') as conn:
        async with conn.cursor() as cur:
            for item in loras:
                try:
                    row_id=int(item['id']) if item.get('id') is not None else None
                    version_id=int(item['version_id']) if item.get('version_id') is not None else None
                    strength=float(item.get('strength',1))
                except (AttributeError,TypeError,ValueError):raise HTTPException(400,'Invalid Krea 2 LoRA selection.')
                if (row_id is None and version_id is None) or not math.isfinite(strength) or not -2<=strength<=2:
                    raise HTTPException(400,'Choose a catalog LoRA with strength between -2 and 2.')
                await cur.execute('SELECT id,version_id,name,version,base_model,file_path FROM lora_metadata WHERE (%s::bigint IS NULL OR id=%s) AND (%s::bigint IS NULL OR version_id=%s) AND is_active=TRUE',
                                  (row_id,row_id,version_id,version_id))
                row=await cur.fetchone()
                if not row or row[4]!='Krea 2' or not row[5]:raise HTTPException(400,'This LoRA is unavailable or is not compatible with Krea 2.')
                if row[0] in seen:raise HTTPException(400,'Choose each Krea 2 LoRA only once.')
                seen.add(row[0])
                result.append(dict(zip(['id','version_id','name','version','base_model','file_path'],row),strength=strength))
    return result
