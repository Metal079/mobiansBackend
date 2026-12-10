-- Private personal evaluation; visibility is controlled by the tester configuration.
INSERT INTO public.generation_models (
    model_id, display_name, base_model, default_cfg, credit_cost, lora_credit_cost,
    supports_sdxl_resolution, supports_regional_prompting, supports_upscale,
    is_active, is_default, display_order, notes
) VALUES (
    'FLUX.2-klein-9B', 'FLUX.2 klein 9B', 'FLUX.2 klein 9B', 1, 20, 0,
    TRUE, FALSE, FALSE, FALSE, FALSE, 998,
    'Private personal comparison. 20-credit placeholder per output. Requires verified weights and explicit evaluation configuration.'
)
ON CONFLICT (model_id) DO NOTHING;
