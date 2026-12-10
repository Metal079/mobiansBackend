-- Allow the MiniMax H3 queue to accept the expanded 5-15 second duration range.

ALTER TABLE video_generation_queue
    DROP CONSTRAINT IF EXISTS video_generation_queue_duration_seconds_check;

ALTER TABLE video_generation_queue
    ADD CONSTRAINT video_generation_queue_duration_seconds_check
    CHECK (duration_seconds BETWEEN 5 AND 15);
