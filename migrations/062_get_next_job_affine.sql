-- Model-affine claiming for the local GPU workers.
--
-- A worker may take a free-queue job for a model it already has in VRAM ahead
-- of older free jobs, but only a job submitted within free_window_seconds
-- after the oldest waiting one. Priority jobs keep strict first-in-first-out
-- order ahead of every free job (priority_window_seconds defaults to 0).
--
-- The claim itself is still made by get_next_jobs, so its locking, its
-- ordering, ownership protection and any maintenance guard placed on it apply
-- unchanged. With a window of 0, or no resident models, this function is
-- exactly get_next_jobs(1, model_names, job_environment).
--
-- No tables or columns change. get_next_jobs is not modified; workers that do
-- not call this function (the remote worker) are unaffected.
-- Undo: DROP FUNCTION public.get_next_job_affine(text[], text, text[], integer, integer);
CREATE OR REPLACE FUNCTION public.get_next_job_affine(
    model_names text[],
    job_environment text,
    resident_models text[],
    free_window_seconds integer,
    priority_window_seconds integer DEFAULT 0
)
 RETURNS SETOF generation_queue
 LANGUAGE plpgsql
AS $function$
DECLARE
    normalized_job_environment TEXT := lower(coalesce(job_environment, 'prod'));
    head RECORD;
    window_seconds INTEGER;
    preferred_model TEXT;
BEGIN
    IF normalized_job_environment NOT IN ('prod', 'test', 'all') THEN
        RAISE EXCEPTION
            'Invalid job_environment value: %. Expected one of: prod, test, all',
            job_environment
            USING ERRCODE = '22023';
    END IF;

    PERFORM set_config('lock_timeout', '250ms', true);

    -- The job plain first-in-first-out order would take now. Read only.
    SELECT gq.model, gq.create_date, coalesce(gq.fast_pass_enabled, false) AS is_priority
    INTO head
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
        gq.create_date ASC,
        gq.id ASC
    LIMIT 1;

    IF FOUND THEN
        window_seconds := CASE WHEN head.is_priority
                               THEN coalesce(priority_window_seconds, 0)
                               ELSE coalesce(free_window_seconds, 0) END;

        IF window_seconds > 0
           AND array_length(resident_models, 1) IS NOT NULL
           AND NOT (head.model = ANY(resident_models)) THEN
            -- Oldest job of the same tier for a model already in VRAM,
            -- submitted no later than the window after the head job. The row
            -- is locked so that the claim below takes this job or an older one.
            SELECT gq.model
            INTO preferred_model
            FROM generation_queue gq
            WHERE gq.status = 'pending'
              AND gq.model = ANY(resident_models)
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
              AND coalesce(gq.fast_pass_enabled, false) = head.is_priority
              AND gq.create_date <= head.create_date + make_interval(secs => window_seconds)
            ORDER BY gq.create_date ASC, gq.id ASC
            LIMIT 1
            FOR UPDATE SKIP LOCKED;
        END IF;
    END IF;

    IF preferred_model IS NOT NULL THEN
        RETURN QUERY
        SELECT * FROM public.get_next_jobs(1::smallint, ARRAY[preferred_model]::text[], job_environment);
    ELSE
        RETURN QUERY
        SELECT * FROM public.get_next_jobs(1::smallint, model_names, job_environment);
    END IF;

EXCEPTION
    WHEN lock_not_available THEN
        RETURN;
END;
$function$;
