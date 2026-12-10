-- Private character galleries. Media is independent of expiring generation jobs.
CREATE TABLE IF NOT EXISTS user_characters (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name VARCHAR(80) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_user_characters_owner ON user_characters(user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS user_character_images (
    id UUID PRIMARY KEY,
    character_id UUID NOT NULL REFERENCES user_characters(id) ON DELETE CASCADE,
    recipe JSONB NOT NULL,
    image_blob BYTEA NOT NULL,
    thumbnail_blob BYTEA NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (octet_length(image_blob) <= 2097152),
    CHECK (octet_length(thumbnail_blob) <= 131072)
);
CREATE INDEX IF NOT EXISTS idx_character_images_parent ON user_character_images(character_id, created_at);
