-- Per-job audio and delivery format options for generated media.

ALTER TABLE video_generation_queue
    ADD COLUMN IF NOT EXISTS disable_sound BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS output_format VARCHAR(16) NOT NULL DEFAULT 'video';

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'video_generation_queue_output_format_check'
          AND conrelid = 'video_generation_queue'::regclass
    ) THEN
        ALTER TABLE video_generation_queue
            ADD CONSTRAINT video_generation_queue_output_format_check
            CHECK (output_format IN ('video', 'gif'));
    END IF;
END $$;

UPDATE video_generation_queue
SET disable_sound = TRUE
WHERE output_format = 'gif' AND disable_sound = FALSE;
