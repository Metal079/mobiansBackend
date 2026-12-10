-- Daily record of the Discord server's size, written by the Discord bot (community.py in the bot's repository).
-- Until now nothing recorded member counts, so "is the server growing?" could not be answered.
-- Apply before restarting the bot with its community features (the bot logs and carries on if it is missing).
--
-- One row per site day (America/Chicago). member_count is the server's size at the bot's latest snapshot
-- that day; joins and leaves are counted as they happen while the bot is running.
CREATE TABLE IF NOT EXISTS discord_member_stats (
    day DATE PRIMARY KEY,
    member_count INTEGER,
    joins INTEGER NOT NULL DEFAULT 0,
    leaves INTEGER NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- The trend, week by week:
-- SELECT date_trunc('week', day)::date AS week, MAX(member_count) AS members, SUM(joins) AS joins, SUM(leaves) AS leaves
-- FROM discord_member_stats GROUP BY 1 ORDER BY 1 DESC LIMIT 12;

-- Rollback: DROP TABLE discord_member_stats;
