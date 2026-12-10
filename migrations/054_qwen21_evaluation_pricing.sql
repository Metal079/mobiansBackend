-- Private evaluation only; preserve the current per-output placeholder price.
INSERT INTO public.generation_models (
    model_id, display_name, base_model, default_cfg, credit_cost, lora_credit_cost,
    supports_sdxl_resolution, supports_regional_prompting, supports_upscale,
    is_active, is_default, display_order, notes
) VALUES (
    'Qwen-Image-2.1', 'Qwen Image 2.1', 'Qwen Image 2.1', 1, 20, 0,
    TRUE, FALSE, FALSE, FALSE, FALSE, 998,
    'Private personal evaluation; ConvRot INT8, 40 steps, one output. Server-side tester allowlist required.'
)
ON CONFLICT (model_id) DO NOTHING;
