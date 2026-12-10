-- One output per priority generation/edit. Preview access remains server-gated.
INSERT INTO public.generation_models (
    model_id, display_name, base_model, default_cfg, credit_cost, lora_credit_cost,
    supports_sdxl_resolution, supports_regional_prompting, supports_upscale,
    is_active, is_default, display_order, notes
) VALUES (
    'FLUX.2-klein-4B', 'FLUX.2 klein 4B', 'FLUX.2 klein 4B', 1, 20, 0,
    TRUE, FALSE, FALSE, FALSE, FALSE, 999,
    'Private image-editing preview. Price covers one output, including up to two supplementary references. Access is controlled by IMAGE_EDIT_EVAL settings.'
)
ON CONFLICT (model_id) DO NOTHING;
