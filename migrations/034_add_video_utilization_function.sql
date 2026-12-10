-- Report video generation utilization over the rolling 24-hour period ending now.
-- A period is busy when one or more queue entries were processing. Overlapping
-- processing intervals are merged so busy time is never counted more than once.

CREATE OR REPLACE FUNCTION public.get_video_generation_utilization_24h()
RETURNS TABLE (
    window_start TIMESTAMPTZ,
    window_end TIMESTAMPTZ,
    busy_hours NUMERIC,
    idle_hours NUMERIC,
    busy_percent NUMERIC,
    idle_percent NUMERIC
)
LANGUAGE sql
STABLE
AS $function$
WITH params AS (
    SELECT
        NOW() - INTERVAL '24 hours' AS from_ts,
        NOW() AS to_ts
),
bounded_runs AS (
    SELECT
        GREATEST(queue.started_at, params.from_ts) AS start_ts,
        LEAST(
            CASE
                WHEN queue.status = 'processing' THEN params.to_ts
                ELSE queue.completed_at
            END,
            params.to_ts
        ) AS end_ts
    FROM public.video_generation_queue AS queue
    CROSS JOIN params
    WHERE queue.started_at IS NOT NULL
      AND queue.started_at < params.to_ts
      AND (
          queue.status = 'processing'
          OR queue.completed_at > params.from_ts
      )
),
events AS (
    SELECT start_ts AS event_ts, 1 AS active_change
    FROM bounded_runs
    WHERE end_ts > start_ts

    UNION ALL

    SELECT end_ts AS event_ts, -1 AS active_change
    FROM bounded_runs
    WHERE end_ts > start_ts
),
event_points AS (
    SELECT event_ts, SUM(active_change) AS active_change
    FROM events
    GROUP BY event_ts
),
segments AS (
    SELECT
        event_ts AS segment_start,
        LEAD(event_ts) OVER (ORDER BY event_ts) AS segment_end,
        SUM(active_change) OVER (ORDER BY event_ts) AS active_jobs
    FROM event_points
),
usage AS (
    SELECT COALESCE(
        SUM(segment_end - segment_start) FILTER (WHERE active_jobs > 0),
        INTERVAL '0 seconds'
    ) AS busy_time
    FROM segments
)
SELECT
    params.from_ts AS window_start,
    params.to_ts AS window_end,
    ROUND(EXTRACT(EPOCH FROM usage.busy_time)::NUMERIC / 3600, 2) AS busy_hours,
    ROUND(
        EXTRACT(EPOCH FROM (params.to_ts - params.from_ts - usage.busy_time))::NUMERIC / 3600,
        2
    ) AS idle_hours,
    ROUND(
        100 * EXTRACT(EPOCH FROM usage.busy_time)::NUMERIC
            / EXTRACT(EPOCH FROM (params.to_ts - params.from_ts))::NUMERIC,
        2
    ) AS busy_percent,
    ROUND(
        100 * (
            1 - EXTRACT(EPOCH FROM usage.busy_time)::NUMERIC
                / EXTRACT(EPOCH FROM (params.to_ts - params.from_ts))::NUMERIC
        ),
        2
    ) AS idle_percent
FROM params
CROSS JOIN usage;
$function$;

