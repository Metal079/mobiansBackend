-- MiniMax H3 Image as an editor the site can switch to (image_edit.SITE_EDITORS). Run after 073.
--
-- The row is added switched OFF: nothing changes for visitors and FLUX.2 klein 4B stays the site's editor.
-- The switch itself is a separate step, ops/set_site_editor.py, which turns this row on and Klein's off
-- (and the other way round to go back). Running this file again never switches the site: it does not touch
-- is_active of a row that exists.
--
-- Apply it only once an API that knows this model is running. An older API does not recognise the id as an
-- editing model and would list the row, if someone switched it on, as an ordinary generation model.
--
-- Priority costs 40 credits (the owner's decision of 2026-12-04); the free queue costs zero.
BEGIN;
INSERT INTO public.generation_models (
    model_id, display_name, base_model, default_cfg, credit_cost, lora_credit_cost,
    supports_sdxl_resolution, supports_regional_prompting, supports_upscale,
    is_active, is_default, display_order, notes
) VALUES (
    'MiniMax-H3-Image', 'MiniMax H3 Image', 'MiniMax H3 Image', 1, 40, 0,
    TRUE, FALSE, FALSE, FALSE, FALSE, 999,
    'AI editor; the site''s editor while this row is active (ops/set_site_editor.py). One output of about 4 MP; image 1 plus up to three more pictures; 6 steps, CFG 1; Prompt Enhancement on by default. Priority costs 40 credits; free queue available.'
)
ON CONFLICT (model_id) DO UPDATE SET
    display_name=EXCLUDED.display_name, base_model=EXCLUDED.base_model,
    default_cfg=EXCLUDED.default_cfg, credit_cost=EXCLUDED.credit_cost,
    lora_credit_cost=EXCLUDED.lora_credit_cost,
    supports_sdxl_resolution=EXCLUDED.supports_sdxl_resolution,
    supports_regional_prompting=FALSE, supports_upscale=FALSE,
    is_default=FALSE, notes=EXCLUDED.notes;
COMMIT;
