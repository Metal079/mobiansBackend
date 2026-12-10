-- Migration: Add dynamic prompt template to generation_queue
-- Date: 2026-05-05
-- Description: Preserves the user's original dynamic prompt template.

ALTER TABLE generation_queue
    ADD COLUMN IF NOT EXISTS prompt_template TEXT;

COMMENT ON COLUMN generation_queue.prompt_template IS
    'Original dynamic prompt template submitted by the user before expansion. NULL for regular prompts.';