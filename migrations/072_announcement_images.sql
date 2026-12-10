-- Markup and image references do not count toward the 4,000 characters of post text.
ALTER TABLE announcements DROP CONSTRAINT IF EXISTS announcements_body_html_check;
ALTER TABLE announcements ADD CONSTRAINT announcements_body_html_check
    CHECK (char_length(body_html) <= 64000);

CREATE TABLE IF NOT EXISTS announcement_images (
    id UUID PRIMARY KEY,
    post_id BIGINT NOT NULL REFERENCES announcements(id) ON DELETE CASCADE,
    image_data BYTEA NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_announcement_images_post ON announcement_images(post_id);
