-- Migration: Add job-environment filtering for generator dequeue
-- Date: 2026-02-23
-- Description:
--   Adds an overloaded get_next_jobs(num_jobs, model_names, job_environment)
--   function so workers can safely split test and production job pickup.
--   - test: only rows with is_dev_job = TRUE
--   - prod: rows where is_dev_job IS NOT TRUE (treat NULL as prod)
--   - all: disables environment filtering (emergency/admin mode)

CREATE OR REPLACE FUNCTION public.get_next_jobs(
    num_jobs SMALLINT,
    model_names TEXT[],
    job_environment TEXT
)
RETURNS SETOF generation_queue
LANGUAGE plpgsql
AS $$
DECLARE
    normalized_job_environment TEXT := lower(coalesce(job_environment, 'prod'));
BEGIN
    IF normalized_job_environment NOT IN ('prod', 'test', 'all') THEN
        RAISE EXCEPTION
            'Invalid job_environment value: %. Expected one of: prod, test, all',
            job_environment
            USING ERRCODE = '22023';
    END IF;

    RETURN QUERY
    WITH next_job AS (
        SELECT *
        FROM generation_queue gq
        WHERE gq.status = 'pending'
          AND (
              array_length(model_names, 1) IS NULL
              OR gq.model = ANY(model_names)
          )
          AND (
              normalized_job_environment = 'all'
              OR (
                  normalized_job_environment = 'test'
                  AND gq.is_dev_job IS TRUE
              )
              OR (
                  normalized_job_environment = 'prod'
                  AND gq.is_dev_job IS NOT TRUE
              )
          )
        ORDER BY
            CASE WHEN gq.fast_pass_enabled THEN 0 ELSE 1 END,
            gq.create_date ASC
        LIMIT num_jobs
        FOR UPDATE
    )
    UPDATE generation_queue gq
    SET status = 'processing'
    FROM next_job
    WHERE gq.id = next_job.id
    RETURNING gq.*;
END;
$$;

-- Backward-compatible legacy signature:
-- existing workers call get_next_jobs(num_jobs, model_names).
-- Route those calls through prod filtering so old workers continue to run
-- without ever picking test/dev jobs.
CREATE OR REPLACE FUNCTION public.get_next_jobs(
    num_jobs SMALLINT,
    model_names TEXT[] DEFAULT NULL::TEXT[]
)
RETURNS SETOF generation_queue
LANGUAGE sql
AS $$
    SELECT *
    FROM public.get_next_jobs(num_jobs, model_names, 'prod');
$$;

-- Helps dequeue scans when environment filtering is enabled.
CREATE INDEX IF NOT EXISTS idx_generation_queue_pending_is_dev_job_priority
ON generation_queue (is_dev_job, fast_pass_enabled DESC, create_date ASC)
WHERE status = 'pending';
