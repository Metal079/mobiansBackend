-- Migration: Add cleanup_orphaned_jobs_minutes function
-- Date: 2026-02-16
-- Description: More aggressive orphan cleanup using minutes instead of hours,
--              so stuck 'processing' jobs are caught much sooner.

CREATE OR REPLACE FUNCTION cleanup_orphaned_jobs_minutes(
    p_max_age_minutes INTEGER DEFAULT 15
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
    -- Find orphaned jobs: pending/processing for too long
    FOR v_job IN
        SELECT id, user_id, credit_cost
        FROM generation_queue
        WHERE status IN ('pending', 'processing')
          AND create_date < NOW() - (p_max_age_minutes || ' minutes')::INTERVAL
        FOR UPDATE SKIP LOCKED
    LOOP
        -- Mark as failed
        UPDATE generation_queue
        SET status = 'failed',
            error_message = 'Job timed out (orphaned cleanup after ' || p_max_age_minutes || ' minutes)',
            refunded = CASE WHEN credit_cost > 0 AND user_id IS NOT NULL AND NOT refunded THEN TRUE ELSE refunded END,
            refunded_at = CASE WHEN credit_cost > 0 AND user_id IS NOT NULL AND NOT refunded THEN NOW() ELSE refunded_at END
        WHERE id = v_job.id;

        -- Refund credits if applicable
        IF v_job.credit_cost > 0 AND v_job.user_id IS NOT NULL THEN
            UPDATE users
            SET credits = credits + v_job.credit_cost
            WHERE id = v_job.user_id;

            INSERT INTO credit_transactions (user_id, amount, balance_after, transaction_type, job_id, description)
            SELECT v_job.user_id, v_job.credit_cost, u.credits, 'refund', v_job.id,
                   'Orphaned job cleanup (timeout after ' || p_max_age_minutes || ' min) - automatic refund'
            FROM users u WHERE u.id = v_job.user_id;

            v_total_credits := v_total_credits + v_job.credit_cost;
        END IF;

        v_total_jobs := v_total_jobs + 1;
    END LOOP;

    RETURN QUERY SELECT v_total_jobs, v_total_credits;
END;
$$ LANGUAGE plpgsql;
