-- Migration: Allow duplicate LoRA names and versions
-- Date: 2026-05-25

ALTER TABLE lora_metadata
    DROP CONSTRAINT IF EXISTS unique_name_version;

DROP INDEX IF EXISTS unique_name_version;

CREATE INDEX IF NOT EXISTS idx_lora_metadata_name_version
    ON lora_metadata(name, version);

CREATE INDEX IF NOT EXISTS idx_lora_metadata_version_id
    ON lora_metadata(version_id)
    WHERE version_id IS NOT NULL;