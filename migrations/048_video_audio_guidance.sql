-- Apply before the API and worker update. A legacy worker cannot advertise this capability.
ALTER TABLE video_service_state
    ADD COLUMN IF NOT EXISTS original_audio_guidance_heartbeat_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS original_audio_guidance_version SMALLINT NOT NULL DEFAULT 0;
ALTER TABLE video_generation_queue
    ADD COLUMN IF NOT EXISTS original_audio_guidance BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS match_original_audio_length BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE video_generation_queue DROP CONSTRAINT IF EXISTS video_audio_guidance_options_check;
ALTER TABLE video_generation_queue ADD CONSTRAINT video_audio_guidance_options_check CHECK (
    (NOT match_original_audio_length OR original_audio_guidance)
    AND (NOT original_audio_guidance OR (
        original_audio_reference IS NOT NULL AND generation_mode='ref2v'
        AND output_format='video' AND NOT disable_sound
        AND output_frame_count IS NOT NULL AND output_frame_count BETWEEN 124 AND 481
        AND output_frame_count % 17 = 5
    ))
);
