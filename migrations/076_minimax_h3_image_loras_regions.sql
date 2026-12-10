-- MiniMax H3 Image in the model select takes LoRAs and regional prompts (h3_generation.py). Run after 075, and only
-- with an API that has those rules (the image mobians-api:h3-loras-regions-20261205 or later) and an image worker
-- that applies them (worker commit d86f8dd or later on the machine that serves the model).
--
-- base_model becomes 'MiniMax H3 Image', Civitai's name for the model. That one value is what ties everything
-- together: the downloader files a requested LoRA under the base model Civitai reports, the site's LoRA panel and
-- request dialog show and search by the selected model's base model, and the API takes a job's LoRAs only from
-- catalog rows whose base model is this one. With the old value ('MiniMax H3') none of its LoRAs would match.
-- A LoRA costs 5 credits on a priority job, as on every other model that takes LoRAs.
-- supports_regional_prompting is set for the record; the API's own answer (h3_generation.capabilities) decides.
--
-- Running 075 again afterwards puts the old base model and price back; run this file again after it.
BEGIN;
UPDATE public.generation_models
SET base_model = 'MiniMax H3 Image',
    lora_credit_cost = 5,
    supports_regional_prompting = TRUE,
    notes = 'MiniMax H3 Image as a generation model: four pictures from a prompt, 6 steps, CFG 1; LoRAs made for the model (base model MiniMax H3 Image, up to 3) and regional prompts; no negative prompt or upscale. The same model as the editor (MiniMax-H3-Image), served by the same worker. Priority costs 40 credits plus 5 a LoRA; free queue available.'
WHERE model_id = 'MiniMax-H3-Image-T2I';
COMMIT;
