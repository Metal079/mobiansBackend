-- Migration: Add image_blob column to lora_metadata for admin-uploaded previews

ALTER TABLE lora_metadata
    ADD COLUMN IF NOT EXISTS image_blob BYTEA;

COMMENT ON COLUMN lora_metadata.image_blob IS 'Optimized WebP preview image stored in DB (admin upload).';
