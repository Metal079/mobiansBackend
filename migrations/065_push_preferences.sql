-- Notification preferences per device, and the bookkeeping for daily-bonus reminders.
--
-- APPLY BEFORE deploying the backend that uses it: the job notifier filters on notify_jobs, so a backend
-- running without these columns would stop sending "your image is ready" pushes.
--
-- Three kinds of push, each a switch on the subscription (one row per browser/device):
--   notify_jobs       "your image / video / LoRA is ready"   on by default (what every existing subscriber asked for)
--   notify_reminders  "claim today's bonus to keep your streak"  OFF by default
--   notify_news       "what's new" posts an admin chose to push   OFF by default
-- Existing subscribers therefore keep exactly what they have and are not enrolled in anything new.
-- Adding columns with a constant default does not rewrite the table (PostgreSQL 11+); mute_token's default
-- differs per row, so that one rewrites this small table once (a few thousand rows).
ALTER TABLE push_subscriptions
    ADD COLUMN IF NOT EXISTS notify_jobs BOOLEAN NOT NULL DEFAULT TRUE,
    ADD COLUMN IF NOT EXISTS notify_reminders BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS notify_news BOOLEAN NOT NULL DEFAULT FALSE,
    -- IANA zone name reported by the browser (e.g. 'Europe/Berlin'); reminders are sent in the local early evening.
    ADD COLUMN IF NOT EXISTS timezone TEXT,
    -- The newest announcement already pushed to this device, so each is delivered at most once.
    ADD COLUMN IF NOT EXISTS last_news_id BIGINT,
    -- An unguessable value per device, carried by the "Turn off" button of the reminder and news notifications
    -- sent to that device. All it can do is switch one of those two kinds off for that device (GET /push/mute).
    ADD COLUMN IF NOT EXISTS mute_token TEXT NOT NULL DEFAULT replace(gen_random_uuid()::text, '-', '');
CREATE UNIQUE INDEX IF NOT EXISTS push_subscriptions_mute_token_key ON push_subscriptions (mute_token);

-- One row per account that has ever been sent a daily-bonus reminder.
CREATE TABLE IF NOT EXISTS push_reminder_state (
    user_id UUID PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    last_sent_on DATE,                        -- site day (America/Chicago) of the latest reminder: at most one a day
    unanswered INTEGER NOT NULL DEFAULT 0,    -- reminders in a row that were not followed by a claim that day
    paused_at TIMESTAMPTZ                     -- set after three unanswered; cleared when the user turns reminders on again
);

-- Who gets what:
-- SELECT COUNT(*) AS devices, COUNT(*) FILTER (WHERE notify_jobs) AS jobs,
--        COUNT(*) FILTER (WHERE notify_reminders) AS reminders, COUNT(*) FILTER (WHERE notify_news) AS news
-- FROM push_subscriptions;
--
-- Reminders sent per day and how many were paused:
-- SELECT last_sent_on, COUNT(*) FROM push_reminder_state GROUP BY 1 ORDER BY 1 DESC LIMIT 14;
-- SELECT COUNT(*) FROM push_reminder_state WHERE paused_at IS NOT NULL;

-- Rollback (after rolling the backend back):
-- DROP TABLE push_reminder_state;
-- ALTER TABLE push_subscriptions DROP COLUMN notify_jobs, DROP COLUMN notify_reminders, DROP COLUMN notify_news,
--     DROP COLUMN timezone, DROP COLUMN last_news_id, DROP COLUMN mute_token;
