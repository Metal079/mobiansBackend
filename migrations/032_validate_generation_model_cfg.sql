-- Migration: Enforce generation model CFG values within the website slider range.
-- Date: 2026-06-27
--
-- This intentionally fails before adding the constraint if existing rows are
-- outside the valid integer range, so bad model settings are fixed explicitly
-- instead of being silently coerced by the website.

DO $$
DECLARE
    bad_rows TEXT;
BEGIN
    SELECT STRING_AGG(model_id || '=' || default_cfg, ', ' ORDER BY display_order, model_id)
    INTO bad_rows
    FROM public.generation_models
    WHERE default_cfg < 1 OR default_cfg > 15 OR default_cfg <> TRUNC(default_cfg);

    IF bad_rows IS NOT NULL THEN
        RAISE EXCEPTION 'Fix generation_models.default_cfg values before applying this migration: %', bad_rows;
    END IF;
END $$;

ALTER TABLE public.generation_models
    DROP CONSTRAINT IF EXISTS generation_models_default_cfg_check;

ALTER TABLE public.generation_models
    ADD CONSTRAINT generation_models_default_cfg_check
    CHECK (default_cfg >= 1 AND default_cfg <= 15 AND default_cfg = TRUNC(default_cfg));
