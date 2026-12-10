-- "New features" notifications for everyone who already has notifications on.
--
-- Owner's decision, 2026-11-13: the news switch (migration 065) starts ON, for the devices that subscribed
-- before the switches existed as well as for new ones. Until now those devices were left with finished-job
-- notifications only. After this, a device gets news unless its owner unticks "New features" in the Account
-- panel or presses "Turn off news" on a news notification.
--
-- What they will receive: only posts an admin publishes with "Also send a push notification" ticked, at most
-- one in 72 hours, delivered between 09:00 and 21:59 on the device's own clock.
--
-- Run once, before the new site goes live (nobody can have unticked the switch yet). It is safe to run
-- again: the block below does its work only while the column still defaults to off, so a second run changes
-- nothing and cannot switch news back on for someone who turned it off in the meantime.
-- Can be applied before or after the backend; needs migration 065.
DO $$
BEGIN
    IF (SELECT column_default FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = 'push_subscriptions' AND column_name = 'notify_news')
       IS DISTINCT FROM 'true' THEN
        UPDATE push_subscriptions SET notify_news = TRUE WHERE NOT notify_news;
        -- Devices that subscribe through a site version that does not send its choices yet start with news on too.
        ALTER TABLE push_subscriptions ALTER COLUMN notify_news SET DEFAULT TRUE;
    END IF;
END $$;

-- How many devices would a news push reach?
-- SELECT COUNT(*) AS devices, COUNT(*) FILTER (WHERE notify_news) AS news FROM push_subscriptions;

-- Rollback (back to "off unless chosen"; this also switches it off for people who chose it):
-- ALTER TABLE push_subscriptions ALTER COLUMN notify_news SET DEFAULT FALSE;
-- UPDATE push_subscriptions SET notify_news = FALSE;
