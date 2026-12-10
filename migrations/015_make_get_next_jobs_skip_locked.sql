-- Migration: Prevent dequeue head-of-line blocking
-- Date: 2026-04-03
-- Description:
--   Updates get_next_jobs so workers skip locked rows instead of blocking behind
--   the oldest locked pending job. Also applies a short local lock timeout so
--   workers fail fast if a broader table lock is present.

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

    PERFORM set_config('lock_timeout', '250ms', true);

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
        FOR UPDATE SKIP LOCKED
    )
    UPDATE generation_queue gq
    SET status = 'processing'
    FROM next_job
    WHERE gq.id = next_job.id
    RETURNING gq.*;

EXCEPTION
    WHEN lock_not_available THEN
        RETURN;
END;
$$;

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