-- "What's new" posts, written in the admin screen and shown on the site behind a bell with an unread dot.
-- Apply before deploying the backend that serves them (requires 065 for the push option).
--
-- A post is plain text plus one optional link. Publishing can also, if the admin ticks them:
--   * push it to devices that switched "news" on (at most once per device, in their daytime, and only if no
--     other news push went out in the previous 72 hours);
--   * post it to the Discord announcements channel through a webhook.
CREATE TABLE IF NOT EXISTS announcements (
    id BIGSERIAL PRIMARY KEY,
    title VARCHAR(120) NOT NULL,
    body TEXT NOT NULL CHECK (char_length(body) <= 4000),
    link_url TEXT CHECK (link_url IS NULL OR char_length(link_url) <= 500),
    link_label VARCHAR(60),
    status VARCHAR(16) NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'published', 'archived')),
    published_at TIMESTAMPTZ,
    send_push BOOLEAN NOT NULL DEFAULT FALSE,      -- the admin asked for a push when publishing
    post_to_discord BOOLEAN NOT NULL DEFAULT FALSE,
    discord_posted_at TIMESTAMPTZ,                 -- set once the webhook accepted it
    created_by UUID REFERENCES users(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_announcements_published
    ON announcements (published_at DESC) WHERE status = 'published';

-- How far a pushed post reached:
-- SELECT a.id, a.title, a.published_at, COUNT(d.id) AS devices_reached
-- FROM announcements a LEFT JOIN push_subscriptions d ON d.last_news_id >= a.id
-- WHERE a.send_push GROUP BY a.id ORDER BY a.id DESC LIMIT 10;

-- Rollback: DROP TABLE announcements;
