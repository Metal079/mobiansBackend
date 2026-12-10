-- Migration: Preserve dynamic prompt template in synced image history
-- Date: 2026-05-05

ALTER TABLE user_synced_images
    ADD COLUMN IF NOT EXISTS prompt_template TEXT;

COMMENT ON COLUMN user_synced_images.prompt_template IS
    'Original dynamic prompt template for synced images. The prompt column remains the concrete prompt used for generation.';