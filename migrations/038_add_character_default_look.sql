-- A preferred look controls the character cover and first setup shown.
-- Existing rows remain nullable and use their oldest saved image until chosen.
ALTER TABLE user_characters
    ADD COLUMN IF NOT EXISTS default_image_id UUID
    REFERENCES user_character_images(id) ON DELETE SET NULL;

CREATE INDEX IF NOT EXISTS idx_user_characters_default_image
    ON user_characters(default_image_id) WHERE default_image_id IS NOT NULL;
