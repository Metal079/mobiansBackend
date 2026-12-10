-- Apply before the updated worker starts. Old workers cannot advertise support.
ALTER TABLE video_generation_queue
    ADD COLUMN IF NOT EXISTS original_audio_reference SMALLINT,
    ADD COLUMN IF NOT EXISTS original_audio BYTEA;
ALTER TABLE video_generation_queue
    DROP CONSTRAINT IF EXISTS video_original_audio_options_check;
ALTER TABLE video_generation_queue
    ADD CONSTRAINT video_original_audio_options_check CHECK (
        (original_audio_reference IS NULL AND original_audio IS NULL)
        OR (original_audio_reference IS NOT NULL AND original_audio_reference BETWEEN 0 AND 2
            AND original_audio_reference < reference_video_count
            AND generation_mode = 'ref2v' AND output_format = 'video' AND NOT disable_sound)
    );
ALTER TABLE video_service_state
    ADD COLUMN IF NOT EXISTS original_audio_heartbeat_at TIMESTAMPTZ;
