-- Preserve the existing two-minute recovery interval and recovered-job
-- priority. A live generation session owns a lock through inference/delivery.
-- No tables, columns, routes, response shapes or dequeue ordering change.
CREATE OR REPLACE PROCEDURE public.handle_stuck_jobs()
LANGUAGE plpgsql AS $procedure$
DECLARE
    abandoned RECORD;
BEGIN
    FOR abandoned IN
        SELECT id FROM generation_queue
        WHERE status = 'processing'
          AND last_updated_date < LOCALTIMESTAMP - INTERVAL '2 minutes'
        FOR UPDATE SKIP LOCKED
    LOOP
        IF pg_try_advisory_xact_lock(
            hashtextextended('mobians:generation:' || abandoned.id::text, 0)
        ) THEN
            UPDATE generation_queue
            SET status = 'pending', fast_pass_enabled = true
            WHERE id = abandoned.id AND status = 'processing';
        END IF;
    END LOOP;
END;
$procedure$;

CREATE OR REPLACE FUNCTION public.cleanup_orphaned_jobs(p_max_age_hours integer DEFAULT 1)
 RETURNS TABLE(jobs_cleaned integer, credits_refunded integer)
 LANGUAGE plpgsql
AS $function$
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
        -- Active inference/delivery is protected even when queue age is large.
        IF NOT pg_try_advisory_xact_lock(hashtextextended('mobians:generation:' || v_job.id::text, 0)) THEN
            CONTINUE;
        END IF;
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
$function$
;
