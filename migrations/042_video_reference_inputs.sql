-- Existing jobs remain FL2V; each reference has a stable per-kind order.
ALTER TABLE video_generation_queue
    ADD COLUMN IF NOT EXISTS generation_mode VARCHAR(8) NOT NULL DEFAULT 'fl2v'
        CHECK (generation_mode IN ('fl2v', 'ref2v')),
    ADD COLUMN IF NOT EXISTS reference_image_count SMALLINT NOT NULL DEFAULT 0
        CHECK (reference_image_count BETWEEN 0 AND 9),
    ADD COLUMN IF NOT EXISTS reference_video_count SMALLINT NOT NULL DEFAULT 0
        CHECK (reference_video_count BETWEEN 0 AND 3);

CREATE TABLE IF NOT EXISTS video_generation_references (
    job_id UUID NOT NULL REFERENCES video_generation_queue(id) ON DELETE CASCADE,
    kind VARCHAR(8) NOT NULL CHECK (kind IN ('image', 'video')),
    position SMALLINT NOT NULL CHECK (position >= 0),
    media BYTEA,
    mime_type VARCHAR(64) NOT NULL,
    use_audio BOOLEAN NOT NULL DEFAULT FALSE,
    input_name TEXT,
    PRIMARY KEY (job_id, kind, position),
    CHECK ((kind = 'image' AND position < 9) OR (kind = 'video' AND position < 3))
);
