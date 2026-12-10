-- Migration: Add account-backed regional prompt presets
-- Created: 2026-02-14

CREATE TABLE IF NOT EXISTS user_regional_prompt_presets (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name VARCHAR(120) NOT NULL,
    regions JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_user_regional_prompt_presets_user_name
    ON user_regional_prompt_presets(user_id, LOWER(name));

CREATE INDEX IF NOT EXISTS idx_user_regional_prompt_presets_updated
    ON user_regional_prompt_presets(user_id, updated_at DESC);
