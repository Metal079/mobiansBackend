-- Migration: Add refunded column to generation_queue
-- Date: 2024-12-13
-- Description: Adds a refunded boolean column to prevent double-refunds on failed/orphaned jobs

-- Add refunded column to track if credits were already refunded for this job
DO $$ 
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns 
        WHERE table_name = 'generation_queue' AND column_name = 'refunded'
    ) THEN
        ALTER TABLE generation_queue ADD COLUMN refunded BOOLEAN NOT NULL DEFAULT FALSE;
    END IF;
    
    -- Add refunded_at timestamp for audit purposes
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns 
        WHERE table_name = 'generation_queue' AND column_name = 'refunded_at'
    ) THEN
        ALTER TABLE generation_queue ADD COLUMN refunded_at TIMESTAMP WITH TIME ZONE;
    END IF;
END $$;

-- Index for finding jobs that need refunds (failed/orphaned with credits, not yet refunded)
CREATE INDEX IF NOT EXISTS idx_generation_queue_refund_eligible 
ON generation_queue(status, credit_cost, refunded) 
WHERE credit_cost > 0 AND refunded = FALSE;

-- ============================================
-- FUNCTION: Refund credits with double-refund protection
-- ============================================
CREATE OR REPLACE FUNCTION safe_refund_credits(
    p_job_id UUID,
    p_reason TEXT DEFAULT 'Generation failed'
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
    v_new_credits INTEGER;
BEGIN
    -- Get job info with row lock to prevent race conditions
    SELECT user_id, credit_cost, refunded
    INTO v_user_id, v_credit_cost, v_already_refunded
    FROM generation_queue
    WHERE id = p_job_id
    FOR UPDATE;
    
    IF NOT FOUND THEN
        RETURN QUERY SELECT FALSE, 0, 0, 'Job not found'::TEXT;
        RETURN;
    END IF;
    
    -- Check if already refunded
    IF v_already_refunded THEN
        RETURN QUERY SELECT FALSE, 0, 0, 'Already refunded'::TEXT;
        RETURN;
    END IF;
    
    -- Check if there's anything to refund
    IF v_credit_cost <= 0 OR v_user_id IS NULL THEN
        RETURN QUERY SELECT FALSE, 0, 0, 'No credits to refund'::TEXT;
        RETURN;
    END IF;
    
    -- Mark job as refunded first (prevents double-refund in race condition)
    UPDATE generation_queue
    SET refunded = TRUE, refunded_at = NOW()
    WHERE id = p_job_id;
    
    -- Refund credits to user
    UPDATE users
    SET credits = credits + v_credit_cost
    WHERE id = v_user_id
    RETURNING credits INTO v_new_credits;
    
    IF NOT FOUND THEN
        -- Rollback the refunded flag if user not found
        UPDATE generation_queue SET refunded = FALSE, refunded_at = NULL WHERE id = p_job_id;
        RETURN QUERY SELECT FALSE, 0, 0, 'User not found'::TEXT;
        RETURN;
    END IF;
    
    -- Record refund transaction
    INSERT INTO credit_transactions (user_id, amount, balance_after, transaction_type, job_id, description)
    VALUES (v_user_id, v_credit_cost, v_new_credits, 'refund', p_job_id, p_reason);
    
    RETURN QUERY SELECT TRUE, v_new_credits, v_credit_cost, 'Refund successful'::TEXT;
END;
$$ LANGUAGE plpgsql;

-- ============================================
-- FUNCTION: Cleanup orphaned jobs (for scheduled task)
-- ============================================
CREATE OR REPLACE FUNCTION cleanup_orphaned_jobs(
    p_max_age_hours INTEGER DEFAULT 1
)
RETURNS TABLE(
    jobs_cleaned INTEGER,
    credits_refunded INTEGER
) AS $$
DECLARE
    v_total_jobs INTEGER := 0;
    v_total_credits INTEGER := 0;
    v_job RECORD;
BEGIN
    -- Find orphaned jobs: pending/processing for too long with credits
    FOR v_job IN
        SELECT id, user_id, credit_cost
        FROM generation_queue
        WHERE status IN ('pending', 'processing')
          AND credit_cost > 0
          AND refunded = FALSE
          AND user_id IS NOT NULL
          AND create_date < NOW() - (p_max_age_hours || ' hours')::INTERVAL
        FOR UPDATE SKIP LOCKED
    LOOP
        -- Mark as failed
        UPDATE generation_queue
        SET status = 'failed',
            error_message = 'Job timed out (orphaned cleanup)',
            refunded = TRUE,
            refunded_at = NOW()
        WHERE id = v_job.id;
        
        -- Refund credits
        UPDATE users
        SET credits = credits + v_job.credit_cost
        WHERE id = v_job.user_id;
        
        -- Record refund transaction
        INSERT INTO credit_transactions (user_id, amount, balance_after, transaction_type, job_id, description)
        SELECT v_job.user_id, v_job.credit_cost, u.credits, 'refund', v_job.id, 'Orphaned job cleanup - automatic refund'
        FROM users u WHERE u.id = v_job.user_id;
        
        v_total_jobs := v_total_jobs + 1;
        v_total_credits := v_total_credits + v_job.credit_cost;
    END LOOP;
    
    RETURN QUERY SELECT v_total_jobs, v_total_credits;
END;
$$ LANGUAGE plpgsql;
