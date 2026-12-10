-- Private instruction-edit inputs; existing queue functions return the row type.
ALTER TABLE generation_queue ADD COLUMN IF NOT EXISTS edit_input JSONB;
ALTER TABLE user_synced_images ADD COLUMN IF NOT EXISTS edit_provenance JSONB;
ALTER TABLE user_character_images ADD COLUMN IF NOT EXISTS edit_provenance JSONB;
