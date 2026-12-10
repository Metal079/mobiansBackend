-- Where each new account came from. Apply before (or after) deploying the backend that writes it: the
-- backend treats a missing table as a lost measurement and never fails a signup over it.
-- No IP addresses, prompts or free-form text are stored. Rows exist only for accounts created after this ships.
CREATE TABLE IF NOT EXISTS user_signup_attribution (
    user_id UUID PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    provider VARCHAR(16) NOT NULL CHECK (provider IN ('google', 'discord')),
    -- Campaign tags from the address of the visitor's first page in this browser.
    utm_source VARCHAR(120),
    utm_medium VARCHAR(120),
    utm_campaign VARCHAR(200),
    utm_content VARCHAR(200),
    utm_term VARCHAR(200),
    has_gclid BOOLEAN NOT NULL DEFAULT FALSE,   -- arrived from a Google Ads click
    referrer_host VARCHAR(255),                 -- site that linked to us, host name only
    landing_path VARCHAR(255),                  -- first page seen, without its query string
    first_seen_at TIMESTAMPTZ,                  -- first visit in this browser (since tracking began)
    signup_cta VARCHAR(40),                     -- which prompt opened the sign-in (wait-screen, animate, ...)
    signup_path VARCHAR(255),                   -- page they were on when they chose to sign in
    client_id VARCHAR(64),                      -- the browser's own id, as on generation_queue.requester
    anon_jobs_before_signup INTEGER,            -- jobs that browser made without an account (queue keeps ~2 days)
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_signup_attribution_created ON user_signup_attribution (created_at);

-- Signups by source, last 30 days:
-- SELECT COALESCE(utm_source, referrer_host, '(direct)') AS source, signup_cta, COUNT(*)
-- FROM user_signup_attribution WHERE created_at > NOW() - INTERVAL '30 days'
-- GROUP BY 1, 2 ORDER BY 3 DESC;
--
-- Share of new accounts that had already been using the site without one:
-- SELECT COUNT(*) FILTER (WHERE anon_jobs_before_signup > 0) AS converted_guests, COUNT(*) AS signups
-- FROM user_signup_attribution WHERE created_at > NOW() - INTERVAL '30 days';

-- Rollback: DROP TABLE user_signup_attribution;
