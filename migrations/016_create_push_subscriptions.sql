-- Migration: Create push_subscriptions table
-- Date: 2026-04-20
-- Description: Persistent store for Web Push subscriptions so notifications
--              (image ready, LoRA approved/downloaded, etc.) survive backend
--              restarts and can be targeted by user_id across devices.

CREATE TABLE IF NOT EXISTS push_subscriptions (
    id BIGSERIAL PRIMARY KEY,

    -- Owning user (nullable: anonymous browsers still get notifications
    -- for their own in-flight generation via anonymous_id).
    user_id UUID REFERENCES users(id) ON DELETE CASCADE,

    -- Client-generated id used before login (matches NotificationService.userId).
    anonymous_id TEXT,

    -- Web Push subscription fields.
    endpoint TEXT NOT NULL UNIQUE,
    p256dh   TEXT NOT NULL,
    auth     TEXT NOT NULL,

    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_used_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_push_subscriptions_user_id
    ON push_subscriptions(user_id);

CREATE INDEX IF NOT EXISTS idx_push_subscriptions_anonymous_id
    ON push_subscriptions(anonymous_id);

COMMENT ON TABLE push_subscriptions IS
    'Persistent Web Push subscriptions. One row per (endpoint). A single user may have many (one per device/browser).';
