-- History remains independent when a character is deleted.
ALTER TABLE user_synced_images ADD COLUMN IF NOT EXISTS character_id uuid;
ALTER TABLE user_synced_images ADD COLUMN IF NOT EXISTS character_look_id uuid;
