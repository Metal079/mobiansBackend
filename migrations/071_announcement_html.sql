-- Existing announcements keep their literal plain-text bodies.
ALTER TABLE announcements ADD COLUMN IF NOT EXISTS body_html TEXT
    CHECK (char_length(body_html) <= 4000);
