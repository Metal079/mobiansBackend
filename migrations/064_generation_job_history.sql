-- Lasting record of every image job: who queued it, how, and what became of it.
--
-- generation_queue is purged after 48 hours (pg_cron: delete_completed_jobs / delete_failed_jobs) because each
-- row carries about 1 MB of images. This table keeps one slim row per job instead (no prompts, no images):
-- about 20,000 rows a day, roughly 2 GB a year including indexes (estimate).
--
-- job_id is generation_queue.id, the same id that hashes.job_id and image_edit_hashes.job_id carry, so the
-- prompt, negative prompt, seed, CFG and LoRAs of a job are one join away and are not copied here.
-- Decided 2026-11-13: that link is kept permanently, so a prompt stays traceable to the account or
-- browser that made it. There is no foreign key to hashes on purpose (workers write hashes before the
-- history row exists, and hashes is too large to validate a constraint against).
--
-- Written by job_history.py in the backend every 30 minutes; apply before or after deploying it (it retries
-- until the table exists). Development jobs are not copied.
CREATE TABLE IF NOT EXISTS generation_job_history (
    job_id UUID PRIMARY KEY,
    queued_at TIMESTAMPTZ NOT NULL,
    -- When the queue row last changed as of the job finishing: within seconds of the result for a
    -- completed job. Captured once and only replaced if the status itself changes.
    finished_at TIMESTAMPTZ,
    status VARCHAR(50) NOT NULL,                 -- 'completed' or 'failed'
    job_type VARCHAR(50) NOT NULL,
    model VARCHAR(100),                          -- also in hashes; kept here for failed jobs and fast counts
    priority BOOLEAN NOT NULL DEFAULT FALSE,     -- priority queue (credits or FastPass) rather than free
    user_id UUID REFERENCES users(id) ON DELETE SET NULL,   -- NULL: no account
    requester TEXT,                              -- the browser's own random id; NULL before the site sent it
    credit_cost INTEGER NOT NULL DEFAULT 0,
    refunded BOOLEAN NOT NULL DEFAULT FALSE,
    batch_size INTEGER,
    gpu_used TEXT
);
CREATE INDEX IF NOT EXISTS idx_job_history_queued ON generation_job_history (queued_at);
CREATE INDEX IF NOT EXISTS idx_job_history_user ON generation_job_history (user_id, queued_at) WHERE user_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_job_history_requester ON generation_job_history (requester, queued_at) WHERE requester IS NOT NULL;

-- Daily totals by audience and queue. Days are site calendar days (America/Chicago, the daily-bonus clock).
CREATE OR REPLACE VIEW daily_generation_summary AS
SELECT (queued_at AT TIME ZONE 'America/Chicago')::date AS day,
       CASE WHEN user_id IS NULL THEN 'anonymous' ELSE 'account' END AS audience,
       CASE WHEN priority THEN 'priority' ELSE 'free' END AS queue,
       COUNT(*) AS jobs,
       COUNT(*) FILTER (WHERE status = 'completed') AS completed_jobs,
       COUNT(DISTINCT COALESCE(user_id::text, requester)) AS distinct_people,  -- accounts, or guest browsers
       COUNT(*) FILTER (WHERE user_id IS NULL AND requester IS NULL) AS jobs_without_id
FROM generation_job_history
GROUP BY 1, 2, 3;

-- Share of image jobs made without an account, by day:
-- SELECT day, ROUND(100.0 * SUM(jobs) FILTER (WHERE audience = 'anonymous') / SUM(jobs), 1) AS pct_no_account, SUM(jobs) AS jobs
-- FROM daily_generation_summary GROUP BY day ORDER BY day DESC LIMIT 30;
--
-- Guest browsers that came back on a later day (last 30 days):
-- SELECT COUNT(*) FILTER (WHERE days > 1) AS returned, COUNT(*) AS guest_browsers
-- FROM (SELECT requester, COUNT(DISTINCT (queued_at AT TIME ZONE 'America/Chicago')::date) AS days
--       FROM generation_job_history WHERE user_id IS NULL AND requester IS NOT NULL
--         AND queued_at > NOW() - INTERVAL '30 days' GROUP BY requester) g;
--
-- What one account made, with its prompts (hashes holds one row per image):
-- SELECT h.queued_at, h.model, h.status, p.prompt
-- FROM generation_job_history h LEFT JOIN hashes p ON p.job_id = h.job_id AND p.finished_images_index = 0
-- WHERE h.user_id = '<account id>' ORDER BY h.queued_at DESC LIMIT 50;

-- Rollback: DROP VIEW daily_generation_summary; DROP TABLE generation_job_history;
