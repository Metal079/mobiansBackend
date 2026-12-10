-- Four-image RTX 5090 benchmark: 33.1s base, 35.0/40.7/46.6s with 1/2/3 LoRAs.
-- Install the Kroma worker runtime and API capabilities before applying.
INSERT INTO public.generation_models (
    model_id,display_name,base_model,default_cfg,credit_cost,lora_credit_cost,
    supports_sdxl_resolution,supports_regional_prompting,supports_upscale,
    is_active,is_default,display_order,notes
) VALUES (
    'Kroma-Krea2','Kroma Krea 2','Krea 2',1,40,5,
    TRUE,FALSE,FALSE,TRUE,FALSE,80,
    'Kroma OPD INT8; four images; 8 steps; Krea 2 linear LoRAs, maximum 3. RTX 5090 only. Pricing benchmark 2026-10-26.'
)
ON CONFLICT (model_id) DO NOTHING;
