-- Additive: keep this schema and saved data when rolling application code back.
ALTER TABLE user_character_images ADD COLUMN IF NOT EXISTS search_document tsvector NOT NULL DEFAULT '';
UPDATE user_character_images i SET search_document =
    setweight(to_tsvector('simple', c.name || ' ' || coalesce(i.recipe->>'label','')), 'A') ||
    setweight(to_tsvector('simple', coalesce(i.recipe->>'appearance','') || ' ' || coalesce(i.recipe->>'scene','')), 'B')
FROM user_characters c WHERE c.id=i.character_id;
CREATE INDEX IF NOT EXISTS idx_character_look_search ON user_character_images USING gin(search_document);

CREATE TABLE IF NOT EXISTS character_save_requests (
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    request_id uuid NOT NULL,
    payload_hash text NOT NULL,
    character_id uuid NOT NULL,
    image_id uuid NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY(user_id, request_id)
);
CREATE INDEX IF NOT EXISTS idx_character_save_expiry ON character_save_requests(created_at);

CREATE TABLE IF NOT EXISTS character_usage_events (
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    event_id uuid NOT NULL,
    event_type text NOT NULL CHECK(event_type IN ('character_saved','look_saved','loaded')),
    character_id uuid NOT NULL,
    image_id uuid NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY(user_id, event_id)
);
CREATE INDEX IF NOT EXISTS idx_character_usage_user_date ON character_usage_events(user_id, created_at);

-- No queue FK: outcomes must survive queue expiration. No prompt/media copies.
CREATE TABLE IF NOT EXISTS character_job_usage (
    job_id uuid PRIMARY KEY,
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    character_id uuid NOT NULL,
    image_id uuid NOT NULL,
    queue_type text NOT NULL,
    credit_cost integer NOT NULL DEFAULT 0,
    status text NOT NULL DEFAULT 'pending',
    refunded boolean NOT NULL DEFAULT false,
    created_at timestamptz NOT NULL DEFAULT now(),
    completed_at timestamptz
);
CREATE INDEX IF NOT EXISTS idx_character_jobs_pending ON character_job_usage(status) WHERE completed_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_character_jobs_user_date ON character_job_usage(user_id, created_at);
