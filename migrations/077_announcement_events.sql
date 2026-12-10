-- Who interacted with a "What's new" post, for the counts in the admin screen.
-- Apply before deploying the backend that records them (requires 066).
--
-- One row per person, post and kind, so a count is of people, not of clicks:
--   view      the post's title was on screen in the What's new window
--   link      the post's button was clicked
--   push_tap  the news notification for the post was tapped
-- A person is their account when signed in ('u:' + account id), otherwise the random id their browser made
-- for itself ('b:' + the site's notifications-user-id). Someone seen both signed out and signed in counts twice.
CREATE TABLE IF NOT EXISTS announcement_events (
    announcement_id BIGINT NOT NULL REFERENCES announcements(id) ON DELETE CASCADE,
    kind VARCHAR(16) NOT NULL CHECK (kind IN ('view', 'link', 'push_tap')),
    viewer VARCHAR(80) NOT NULL,
    signed_in BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (announcement_id, kind, viewer)
);

-- Counts per post:
-- SELECT announcement_id, kind, COUNT(*) AS people, COUNT(*) FILTER (WHERE signed_in) AS signed_in
-- FROM announcement_events GROUP BY 1, 2 ORDER BY 1 DESC, 2;

-- Rollback: DROP TABLE announcement_events;
