-- Migration: Store generation model UI/pricing settings in Postgres
-- Date: 2026-06-26
--
-- This table is intentionally limited to settings the website/backend can
-- consume directly. Worker/runtime settings such as model file paths and GPU
-- routing still live in generator_model_config.py.

CREATE TABLE IF NOT EXISTS public.generation_models (
    model_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    base_model TEXT NOT NULL,
    default_cfg NUMERIC(5, 2) NOT NULL DEFAULT 7.0 CHECK (default_cfg >= 0),
    credit_cost INTEGER NOT NULL DEFAULT 0 CHECK (credit_cost >= 0),
    lora_credit_cost INTEGER NOT NULL DEFAULT 0 CHECK (lora_credit_cost >= 0),
    supports_sdxl_resolution BOOLEAN NOT NULL DEFAULT FALSE,
    supports_regional_prompting BOOLEAN NOT NULL DEFAULT FALSE,
    supports_upscale BOOLEAN NOT NULL DEFAULT TRUE,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    is_default BOOLEAN NOT NULL DEFAULT FALSE,
    display_order INTEGER NOT NULL DEFAULT 0,
    notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_generation_models_one_default
    ON public.generation_models (is_default)
    WHERE is_default = TRUE;

CREATE INDEX IF NOT EXISTS idx_generation_models_active_order
    ON public.generation_models (is_active, display_order, model_id);

CREATE OR REPLACE FUNCTION public.update_generation_models_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_generation_models_updated_at ON public.generation_models;
CREATE TRIGGER trg_generation_models_updated_at
BEFORE UPDATE ON public.generation_models
FOR EACH ROW
EXECUTE FUNCTION public.update_generation_models_updated_at();

INSERT INTO public.generation_models (
    model_id,
    display_name,
    base_model,
    default_cfg,
    credit_cost,
    lora_credit_cost,
    supports_sdxl_resolution,
    supports_regional_prompting,
    supports_upscale,
    is_active,
    is_default,
    display_order
) VALUES
    ('sonicDiffusionV4', 'SonicDiffusionV4', 'SD 1.5', 7.0, 10, 2, FALSE, FALSE, TRUE, TRUE, FALSE, 10),
    ('autismMix', 'autismMix', 'Pony', 4.0, 15, 5, TRUE, TRUE, FALSE, TRUE, FALSE, 20),
    ('novaFurryXL_ilV140', 'novaFurryXL_ilV140', 'Illustrious', 4.0, 15, 5, TRUE, TRUE, TRUE, TRUE, FALSE, 30),
    ('novaMobianXL_v20', 'novaMobianXL_v20', 'Illustrious', 4.0, 15, 5, TRUE, TRUE, TRUE, TRUE, TRUE, 40),
    ('Anima-baseV1', 'Anima-baseV1', 'Anima', 4.0, 20, 5, TRUE, TRUE, TRUE, TRUE, FALSE, 50)
ON CONFLICT (model_id) DO NOTHING;

COMMENT ON TABLE public.generation_models IS
    'Editable generation model settings used by the backend and website.';
COMMENT ON COLUMN public.generation_models.model_id IS
    'Stable model id sent to the generation queue and generator workers.';
COMMENT ON COLUMN public.generation_models.display_name IS
    'Label shown in the website model selector.';
COMMENT ON COLUMN public.generation_models.base_model IS
    'Model family/base type used for LoRA compatibility and credit transaction labels.';
COMMENT ON COLUMN public.generation_models.default_cfg IS
    'Default CFG value applied when users switch to this model.';
COMMENT ON COLUMN public.generation_models.credit_cost IS
    'Priority generation credit cost before LoRA, upscale, or hi-res multipliers.';
COMMENT ON COLUMN public.generation_models.lora_credit_cost IS
    'Additional priority credit cost per selected LoRA before multipliers.';
