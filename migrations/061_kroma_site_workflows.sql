-- Enable after the Kroma workflow runtime is deployed and its GPU tests pass.
UPDATE public.generation_models
SET supports_regional_prompting=TRUE, supports_upscale=TRUE,
    notes='Kroma OPD INT8. Four images, eight steps. Reference img2img, masked/color inpainting, upscale, Enhanced Quality, regional/dynamic/weighted prompts, CFG and negative prompts. RTX 5090. Base 40 credits + 5 per LoRA; standard site upscale/Enhanced multipliers.',
    updated_at=NOW()
WHERE model_id='Kroma-Krea2';
