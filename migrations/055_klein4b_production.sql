-- Klein 4B is the only production instruction editor. Run after 050-054.
-- Pricing remains 20 credits for one priority output; the free queue costs zero.
BEGIN;
INSERT INTO public.generation_models (
    model_id, display_name, base_model, default_cfg, credit_cost, lora_credit_cost,
    supports_sdxl_resolution, supports_regional_prompting, supports_upscale,
    is_active, is_default, display_order, notes
) VALUES (
    'FLUX.2-klein-4B', 'FLUX.2 klein 4B', 'FLUX.2 klein 4B', 1, 20, 0,
    TRUE, FALSE, FALSE, TRUE, FALSE, 999,
    'Production AI editor. One output; main image plus two references; 4 steps, CFG 1. Priority costs 20 credits; free queue available.'
)
ON CONFLICT (model_id) DO UPDATE SET
    display_name=EXCLUDED.display_name, base_model=EXCLUDED.base_model,
    default_cfg=EXCLUDED.default_cfg, credit_cost=EXCLUDED.credit_cost,
    lora_credit_cost=EXCLUDED.lora_credit_cost,
    supports_sdxl_resolution=EXCLUDED.supports_sdxl_resolution,
    supports_regional_prompting=FALSE, supports_upscale=FALSE,
    is_active=TRUE, is_default=FALSE, notes=EXCLUDED.notes;
UPDATE public.generation_models SET is_active=FALSE, is_default=FALSE
WHERE model_id IN ('FLUX.2-klein-9B', 'Qwen-Image-2.1');
COMMIT;
