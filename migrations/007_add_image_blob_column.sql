-- Migration: Add image_blob column for storing actual image data
-- Run this migration to change from blob_storage_key (reference) to image_blob (actual data)

-- Add the new BYTEA column for storing image data
ALTER TABLE user_synced_images ADD COLUMN IF NOT EXISTS image_blob BYTEA;

-- Drop the old blob_storage_key column (no longer needed)
ALTER TABLE user_synced_images DROP COLUMN IF EXISTS blob_storage_key;

-- Add index for faster lookups by user and favorite status
CREATE INDEX IF NOT EXISTS idx_synced_images_favorite ON user_synced_images(user_id, is_favorite);

-- Add index for finding images that need sync (no blob yet)
CREATE INDEX IF NOT EXISTS idx_synced_images_needs_blob ON user_synced_images(user_id) WHERE image_blob IS NULL;
