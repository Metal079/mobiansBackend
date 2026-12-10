-- Read-only operational measurements. Use the same complete Chicago-day bounds
-- for each query; record the release date and observed_at with any export.
-- Credits are not cash revenue. These cohorts do not establish causal impact.
BEGIN READ ONLY;

-- Successful saves and repeat loading on separate days (not maintenance edits).
WITH bounds AS (
  SELECT ((now() AT TIME ZONE 'America/Chicago')::date - 30)::timestamp AT TIME ZONE 'America/Chicago' AS start_at,
         (now() AT TIME ZONE 'America/Chicago')::date::timestamp AT TIME ZONE 'America/Chicago' AS end_at
), events AS (
  SELECT e.* FROM public.character_usage_events e, bounds b
  WHERE e.created_at >= b.start_at AND e.created_at < b.end_at
), reuse AS (
  SELECT user_id, count(DISTINCT (created_at AT TIME ZONE 'America/Chicago')::date) AS days
  FROM events WHERE event_type='loaded' GROUP BY user_id
)
SELECT now() AS observed_at,
  (SELECT count(*) FROM events WHERE event_type='character_saved') AS characters_saved,
  (SELECT count(*) FROM events WHERE event_type IN ('character_saved','look_saved')) AS looks_saved,
  (SELECT count(*) FROM events WHERE event_type='loaded') AS successful_loads,
  (SELECT count(*) FROM reuse) AS accounts_loading,
  (SELECT count(*) FROM reuse WHERE days >= 2) AS accounts_loading_on_multiple_days;

-- Submitted image-job cohort; outcomes continue to mature after the window.
-- Queue cleanup does not remove these rows. Counts are jobs, not output images.
WITH bounds AS (
  SELECT ((now() AT TIME ZONE 'America/Chicago')::date - 30)::timestamp AT TIME ZONE 'America/Chicago' AS start_at,
         (now() AT TIME ZONE 'America/Chicago')::date::timestamp AT TIME ZONE 'America/Chicago' AS end_at
)
SELECT now() AS observed_at, count(*) AS attributed_image_jobs,
  count(DISTINCT user_id) AS accounts_submitting,
  count(*) FILTER (WHERE status='completed') AS completed_jobs,
  count(*) FILTER (WHERE status='failed') AS failed_jobs,
  count(*) FILTER (WHERE status IN ('cancelled','canceled')) AS cancelled_jobs,
  count(*) FILTER (WHERE status='expired') AS expired_without_known_completion,
  count(*) FILTER (WHERE completed_at IS NULL) AS pending_outcomes,
  count(*) FILTER (WHERE queue_type='free') AS free_jobs,
  coalesce(sum(credit_cost),0) AS charged_credits,
  coalesce(sum(credit_cost) FILTER (WHERE refunded),0) AS refunded_credits,
  coalesce(sum(CASE WHEN refunded THEN 0 ELSE credit_cost END),0) AS net_job_credits
FROM public.character_job_usage u, bounds b
WHERE u.created_at >= b.start_at AND u.created_at < b.end_at;

-- Ledger cross-check for the same submission cohort. Include later refunds up
-- to observation time; do not restrict ledger rows to the submission window.
WITH bounds AS (
  SELECT ((now() AT TIME ZONE 'America/Chicago')::date - 30)::timestamp AT TIME ZONE 'America/Chicago' AS start_at,
         (now() AT TIME ZONE 'America/Chicago')::date::timestamp AT TIME ZONE 'America/Chicago' AS end_at
), jobs AS (
  SELECT u.* FROM public.character_job_usage u, bounds b
  WHERE u.created_at >= b.start_at AND u.created_at < b.end_at
), ledger AS (
  SELECT j.job_id, coalesce(sum(t.amount),0) AS credit_delta,
    count(t.id) FILTER (WHERE t.amount < 0) AS debit_rows
  FROM jobs j LEFT JOIN public.credit_transactions t
    ON t.job_id=j.job_id AND t.user_id=j.user_id
    AND (t.transaction_type LIKE 'generation_%' OR t.transaction_type='refund')
  GROUP BY j.job_id
)
SELECT now() AS observed_at, coalesce(-sum(credit_delta),0) AS net_ledger_credits_spent,
  count(*) FILTER (WHERE debit_rows > 1) AS jobs_with_multiple_debits,
  (SELECT count(*) FROM jobs j JOIN ledger l USING(job_id)
   WHERE j.credit_cost > 0 AND l.debit_rows=0) AS paid_jobs_missing_linked_debits
FROM ledger;

-- Purchase activity after first observed character reuse. Purchase amounts are
-- purchased credits, not payment currency. No video attribution is inferred.
WITH bounds AS (
  SELECT ((now() AT TIME ZONE 'America/Chicago')::date - 30)::timestamp AT TIME ZONE 'America/Chicago' AS start_at,
         (now() AT TIME ZONE 'America/Chicago')::date::timestamp AT TIME ZONE 'America/Chicago' AS end_at
), first_use AS (
  SELECT user_id,min(created_at) AS first_at FROM (
    SELECT user_id,created_at FROM public.character_usage_events WHERE event_type='loaded'
    UNION ALL SELECT user_id,created_at FROM public.character_job_usage
  ) usage GROUP BY user_id
), purchases AS (
  SELECT t.user_id,count(*) AS purchases,sum(t.amount) AS purchased_credits
  FROM public.credit_transactions t JOIN first_use u USING(user_id) CROSS JOIN bounds b
  WHERE t.transaction_type='purchase' AND t.created_at >= greatest(b.start_at,u.first_at)
    AND t.created_at < b.end_at
  GROUP BY t.user_id
)
SELECT now() AS observed_at, count(*) AS purchasing_accounts,
  count(*) FILTER (WHERE purchases >= 2) AS repeat_purchasers,
  coalesce(sum(purchases),0) AS purchase_transactions,
  coalesce(sum(purchased_credits),0) AS purchased_credits
FROM purchases;

-- The two queries below need migration 073 (the source column and the browser
-- event types) and return one row per group, not a single row.

-- Events and accounts by type and source. Read picker_opened against loaded,
-- and save_opened against character_saved + look_saved, for each source.
-- A NULL source is an older site version, or anything before the source release;
-- browser events (picker_opened, save_opened, animate_handoff, unlinked) are
-- best-effort and capped per account, so treat them as a lower bound.
WITH bounds AS (
  SELECT ((now() AT TIME ZONE 'America/Chicago')::date - 30)::timestamp AT TIME ZONE 'America/Chicago' AS start_at,
         (now() AT TIME ZONE 'America/Chicago')::date::timestamp AT TIME ZONE 'America/Chicago' AS end_at
)
SELECT now() AS observed_at, e.event_type, e.source,
  count(*) AS events, count(DISTINCT e.user_id) AS accounts
FROM public.character_usage_events e, bounds b
WHERE e.created_at >= b.start_at AND e.created_at < b.end_at
GROUP BY e.event_type, e.source
ORDER BY e.event_type, e.source NULLS LAST;

-- Image jobs per load, by where the character was loaded from. A load counts the
-- jobs submitted by the same account with the same look from the load until that
-- account's next load or 24 hours later, whichever comes first. The next load is
-- found over all of the account's loads, before the date window is applied.
-- Region loads are left out, both as loads and as the next load that closes a
-- window (assumption: placing a character in a region does not change the look
-- a job is attributed to). Loads from the last 24 hours are excluded because
-- their jobs are still arriving, so the final Chicago day is incomplete here.
-- Jobs are counted whatever their outcome. NULL source: older site versions and
-- every load before the source release.
WITH bounds AS (
  SELECT ((now() AT TIME ZONE 'America/Chicago')::date - 30)::timestamp AT TIME ZONE 'America/Chicago' AS start_at,
         (now() AT TIME ZONE 'America/Chicago')::date::timestamp AT TIME ZONE 'America/Chicago' AS end_at
), loads AS (
  SELECT e.user_id, e.image_id, e.source, e.created_at,
    lead(e.created_at) OVER (PARTITION BY e.user_id ORDER BY e.created_at, e.event_id) AS next_load_at
  FROM public.character_usage_events e
  WHERE e.event_type='loaded' AND e.source IS DISTINCT FROM 'region'
), per_load AS (
  SELECT l.source, (
    SELECT count(*) FROM public.character_job_usage u
    WHERE u.user_id=l.user_id AND u.image_id=l.image_id AND u.created_at >= l.created_at
      -- least() ignores a NULL next_load_at, leaving the 24-hour limit.
      AND u.created_at < least(l.next_load_at, l.created_at + interval '24 hours')
  ) AS jobs
  FROM loads l, bounds b
  WHERE l.created_at >= b.start_at AND l.created_at < b.end_at
    AND l.created_at < now() - interval '24 hours'
)
SELECT now() AS observed_at, source, count(*) AS loads,
  count(*) FILTER (WHERE jobs = 0) AS loads_without_jobs,
  count(*) FILTER (WHERE jobs = 1) AS loads_with_one_job,
  count(*) FILTER (WHERE jobs >= 2) AS loads_with_two_or_more_jobs,
  round(avg(jobs), 2) AS average_jobs_per_load
FROM per_load
GROUP BY source
ORDER BY source NULLS LAST;

COMMIT;
