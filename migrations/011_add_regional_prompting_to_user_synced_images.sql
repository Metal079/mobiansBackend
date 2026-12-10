ALTER TABLE user_synced_images
ADD COLUMN IF NOT EXISTS regional_prompting JSONB;
