-- Extension inputs stay separate from frequently-polled queue rows.
ALTER TABLE video_generation_queue
    DROP CONSTRAINT IF EXISTS video_generation_queue_generation_mode_check,
    DROP CONSTRAINT IF EXISTS video_generation_queue_aspect_ratio_check;
ALTER TABLE video_generation_queue
    ADD CONSTRAINT video_generation_queue_generation_mode_check CHECK (generation_mode IN ('fl2v', 'ref2v', 'extend')),
    ADD CONSTRAINT video_generation_queue_aspect_ratio_check CHECK (aspect_ratio IN ('square', 'landscape', 'portrait', 'source')),
    ADD COLUMN IF NOT EXISTS output_frame_count INTEGER CHECK (output_frame_count > 0),
    ADD COLUMN IF NOT EXISTS output_has_audio BOOLEAN;

ALTER TABLE video_service_state ADD COLUMN IF NOT EXISTS extension_heartbeat_at TIMESTAMPTZ;

CREATE TABLE IF NOT EXISTS video_generation_extensions (
    job_id UUID PRIMARY KEY REFERENCES video_generation_queue(id) ON DELETE CASCADE,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    request_id UUID NOT NULL,
    request_fingerprint VARCHAR(64) NOT NULL,
    source_job_id UUID REFERENCES video_generation_queue(id) ON DELETE SET NULL,
    source_media BYTEA,
    source_input_name TEXT,
    source_frame_count INTEGER NOT NULL CHECK (source_frame_count BETWEEN 22 AND 1440),
    source_width INTEGER NOT NULL CHECK (source_width >= 64),
    source_height INTEGER NOT NULL CHECK (source_height >= 64),
    source_has_audio BOOLEAN NOT NULL,
    added_frame_count INTEGER NOT NULL CHECK (added_frame_count > 0 AND added_frame_count % 17 = 0),
    context_frame_count INTEGER NOT NULL DEFAULT 22 CHECK (context_frame_count = 22),
    UNIQUE (user_id, request_id)
);
CREATE INDEX IF NOT EXISTS idx_video_extension_source ON video_generation_extensions(source_job_id)
    WHERE source_job_id IS NOT NULL;
