-- Migration: Add user LoRA preferences for favorites and last-used tracking
-- Created: 2026-01-26

CREATE TABLE IF NOT EXISTS user_lora_preferences (
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    version_id BIGINT NOT NULL,
    is_favorite BOOLEAN NOT NULL DEFAULT FALSE,
    last_used_at TIMESTAMPTZ NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (user_id, version_id)
);

CREATE INDEX IF NOT EXISTS idx_user_lora_preferences_favorite
    ON user_lora_preferences(user_id, is_favorite);

CREATE INDEX IF NOT EXISTS idx_user_lora_preferences_last_used
    ON user_lora_preferences(user_id, last_used_at DESC);
