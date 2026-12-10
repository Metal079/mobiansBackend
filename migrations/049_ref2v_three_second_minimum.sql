-- Ref2V accepts 3–20 seconds. Image animation and extension limits stay intact.
ALTER TABLE video_service_state ADD COLUMN IF NOT EXISTS ref2v_short_heartbeat_at TIMESTAMPTZ;
ALTER TABLE video_generation_queue DROP CONSTRAINT IF EXISTS video_generation_queue_duration_seconds_check;
ALTER TABLE video_generation_queue ADD CONSTRAINT video_generation_queue_duration_seconds_check CHECK (
    (generation_mode='ref2v' AND duration_seconds BETWEEN 3 AND 20)
    OR (generation_mode='fl2v' AND duration_seconds BETWEEN 5 AND 20)
    OR (generation_mode='extend' AND duration_seconds BETWEEN 5 AND 15)
);
ALTER TABLE video_generation_queue DROP CONSTRAINT IF EXISTS video_audio_guidance_options_check;
ALTER TABLE video_generation_queue ADD CONSTRAINT video_audio_guidance_options_check CHECK (
    (NOT match_original_audio_length OR original_audio_guidance)
    AND (NOT original_audio_guidance OR (
        original_audio_reference IS NOT NULL AND generation_mode='ref2v'
        AND output_format='video' AND NOT disable_sound
        AND output_frame_count IS NOT NULL AND output_frame_count BETWEEN 73 AND 481
        AND output_frame_count % 17 = 5
    ))
);
