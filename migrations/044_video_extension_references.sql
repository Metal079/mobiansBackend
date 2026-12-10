-- Preserve existing bookings while new extensions use the last 39 frames.
ALTER TABLE video_generation_extensions
    DROP CONSTRAINT IF EXISTS video_generation_extensions_context_frame_count_check;
ALTER TABLE video_generation_extensions
    ADD CONSTRAINT video_generation_extensions_context_frame_count_check
        CHECK (context_frame_count IN (22, 39)),
    ALTER COLUMN context_frame_count SET DEFAULT 39;

-- A matching timestamp ensures an older worker cannot advertise new capabilities.
ALTER TABLE video_service_state ADD COLUMN IF NOT EXISTS extension_v2_heartbeat_at TIMESTAMPTZ;
