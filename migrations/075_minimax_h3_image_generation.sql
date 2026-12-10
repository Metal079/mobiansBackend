-- MiniMax H3 Image in the site's model select: pictures from a prompt alone (h3_generation.py). Run after 074.
--
-- Its own row, apart from the editor's (MiniMax-H3-Image): an ordinary generation model with its own price, place
-- in the list and on/off switch. The row is added switched OFF. Switch it on (is_active = TRUE, in the admin page
-- or by hand) only when both are in place: an API that knows the id, and an image worker that claims its jobs
-- (the worker serving MiniMax-H3-Image, with MODEL_ALIASES in generator_model_config.py). An API that does not
-- know the id would offer the model with the default options. Running this file again never switches it:
-- is_active of an existing row is left alone.
--
-- Priority costs 40 credits, as for the Krea 2 models: four pictures keep the card about as long (23 s).
-- base_model is the label beside the name in the model select and what LoRAs are matched by (there are none).
BEGIN;
INSERT INTO public.generation_models (
    model_id, display_name, base_model, default_cfg, credit_cost, lora_credit_cost,
    supports_sdxl_resolution, supports_regional_prompting, supports_upscale,
    is_active, is_default, display_order, notes
) VALUES (
    'MiniMax-H3-Image-T2I', 'MiniMax H3 Image', 'MiniMax H3', 1, 40, 0,
    TRUE, FALSE, FALSE, FALSE, FALSE, 82,
    'MiniMax H3 Image as a generation model: four pictures from a prompt, 6 steps, CFG 1, no negative prompt, LoRAs, regions or upscale. The same model as the editor (MiniMax-H3-Image), served by the same worker. Priority costs 40 credits; free queue available.'
)
ON CONFLICT (model_id) DO UPDATE SET
    display_name=EXCLUDED.display_name, base_model=EXCLUDED.base_model,
    default_cfg=EXCLUDED.default_cfg, credit_cost=EXCLUDED.credit_cost,
    lora_credit_cost=EXCLUDED.lora_credit_cost,
    supports_sdxl_resolution=EXCLUDED.supports_sdxl_resolution,
    supports_regional_prompting=FALSE, supports_upscale=FALSE,
    is_default=FALSE, display_order=EXCLUDED.display_order, notes=EXCLUDED.notes;
COMMIT;
