-- New generations accept 5-20 seconds. Extension additions retain their 15s cap.
-- Run the migration in one transaction before restarting the API and worker.
ALTER TABLE video_generation_queue
    DROP CONSTRAINT IF EXISTS video_generation_queue_duration_seconds_check;

ALTER TABLE video_generation_queue
    ADD CONSTRAINT video_generation_queue_duration_seconds_check
    CHECK (duration_seconds BETWEEN 5 AND 20
           AND (generation_mode <> 'extend' OR duration_seconds <= 15));
