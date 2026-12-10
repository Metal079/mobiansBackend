-- MiniMax H3 video generation queue, service state, and idempotent refunds.

CREATE TABLE IF NOT EXISTS video_service_state (
    id SMALLINT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    desired_state VARCHAR(20) NOT NULL DEFAULT 'maintenance'
        CHECK (desired_state IN ('available', 'draining', 'maintenance')),
    maintenance_message TEXT NOT NULL DEFAULT 'Video generation is temporarily under maintenance.',
    worker_heartbeat_at TIMESTAMPTZ,
    worker_status VARCHAR(32) NOT NULL DEFAULT 'offline',
    worker_message TEXT,
    current_job_id UUID,
    disk_free_bytes BIGINT,
    disk_total_bytes BIGINT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO video_service_state (id)
VALUES (1)
ON CONFLICT (id) DO NOTHING;

CREATE TABLE IF NOT EXISTS video_generation_queue (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    status VARCHAR(20) NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'processing', 'completed', 'failed', 'cancelled', 'expired')),
    create_date TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ,
    worker_heartbeat_at TIMESTAMPTZ,
    prompt TEXT NOT NULL,
    audio_prompt TEXT,
    duration_seconds SMALLINT NOT NULL CHECK (duration_seconds BETWEEN 5 AND 15),
    aspect_ratio VARCHAR(16) NOT NULL CHECK (aspect_ratio IN ('square', 'landscape', 'portrait')),
    width INTEGER NOT NULL CHECK (width > 0),
    height INTEGER NOT NULL CHECK (height > 0),
    seed BIGINT NOT NULL CHECK (seed >= 0),
    progress SMALLINT NOT NULL DEFAULT 0 CHECK (progress BETWEEN 0 AND 100),
    first_frame BYTEA,
    first_frame_mime VARCHAR(64),
    first_frame_thumbnail BYTEA,
    first_thumbnail_mime VARCHAR(64),
    last_frame BYTEA,
    last_frame_mime VARCHAR(64),
    last_frame_thumbnail BYTEA,
    last_thumbnail_mime VARCHAR(64),
    first_input_name TEXT,
    last_input_name TEXT,
    comfy_prompt_id TEXT,
    comfy_client_id TEXT,
    output_filename TEXT,
    output_subfolder TEXT,
    output_type VARCHAR(20),
    output_mime VARCHAR(128),
    error_message TEXT,
    credit_cost INTEGER NOT NULL CHECK (credit_cost > 0),
    refunded BOOLEAN NOT NULL DEFAULT FALSE,
    refunded_at TIMESTAMPTZ,
    is_dev_job BOOLEAN NOT NULL DEFAULT FALSE,
    notified_at TIMESTAMPTZ
);

ALTER TABLE video_generation_queue
    ADD COLUMN IF NOT EXISTS comfy_client_id TEXT;

CREATE INDEX IF NOT EXISTS idx_video_queue_claim
    ON video_generation_queue (is_dev_job, create_date)
    WHERE status = 'pending';

CREATE INDEX IF NOT EXISTS idx_video_queue_user_active
    ON video_generation_queue (user_id, status, create_date DESC)
    WHERE status IN ('pending', 'processing');

CREATE INDEX IF NOT EXISTS idx_video_queue_user_recent
    ON video_generation_queue (user_id, create_date DESC);

CREATE INDEX IF NOT EXISTS idx_video_queue_expiry
    ON video_generation_queue (expires_at)
    WHERE status = 'completed';

CREATE INDEX IF NOT EXISTS idx_video_queue_notify
    ON video_generation_queue (status, completed_at)
    WHERE notified_at IS NULL AND status IN ('completed', 'failed');

CREATE OR REPLACE FUNCTION safe_refund_video_credits(
    p_job_id UUID,
    p_reason TEXT DEFAULT 'Video generation failed'
)
RETURNS TABLE(
    success BOOLEAN,
    new_balance INTEGER,
    credits_refunded INTEGER,
    message TEXT
) AS $$
DECLARE
    v_user_id UUID;
    v_credit_cost INTEGER;
    v_already_refunded BOOLEAN;
    v_new_balance INTEGER;
BEGIN
    SELECT user_id, credit_cost, refunded
      INTO v_user_id, v_credit_cost, v_already_refunded
      FROM video_generation_queue
     WHERE id = p_job_id
     FOR UPDATE;

    IF NOT FOUND THEN
        RETURN QUERY SELECT FALSE, 0, 0, 'Job not found'::TEXT;
        RETURN;
    END IF;

    IF v_already_refunded THEN
        SELECT credits INTO v_new_balance FROM users WHERE id = v_user_id;
        RETURN QUERY SELECT FALSE, COALESCE(v_new_balance, 0), 0, 'Already refunded'::TEXT;
        RETURN;
    END IF;

    UPDATE video_generation_queue
       SET refunded = TRUE,
           refunded_at = NOW(),
           updated_at = NOW()
     WHERE id = p_job_id;

    UPDATE users
       SET credits = credits + v_credit_cost
     WHERE id = v_user_id
     RETURNING credits INTO v_new_balance;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'User % not found while refunding video job %', v_user_id, p_job_id;
    END IF;

    INSERT INTO credit_transactions (
        user_id, amount, balance_after, transaction_type, job_id, description
    ) VALUES (
        v_user_id, v_credit_cost, v_new_balance, 'video_refund', p_job_id, p_reason
    );

    RETURN QUERY SELECT TRUE, v_new_balance, v_credit_cost, 'Refund successful'::TEXT;
END;
$$ LANGUAGE plpgsql;
