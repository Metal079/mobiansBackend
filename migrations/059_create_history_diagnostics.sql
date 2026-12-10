-- Apply before deploying browser diagnostics. No prompts, images, URLs, tokens or stacks are stored.
CREATE TABLE IF NOT EXISTS user_history_diagnostics (
    id BIGSERIAL PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    event_id UUID NOT NULL,
    session_id UUID NOT NULL,
    operation VARCHAR(48) NOT NULL,
    error_name VARCHAR(48) NOT NULL,
    details JSONB NOT NULL CHECK (octet_length(details::text) <= 8192),
    received_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (user_id, event_id)
);
CREATE INDEX IF NOT EXISTS idx_history_diagnostics_user_received
    ON user_history_diagnostics (user_id, received_at DESC);
CREATE INDEX IF NOT EXISTS idx_history_diagnostics_received
    ON user_history_diagnostics (received_at);

-- Retention: run daily via the deployment's scheduler, including when no new reports arrive.
-- The ingest endpoint also purges up to 500 expired rows per accepted report.
-- DELETE FROM user_history_diagnostics WHERE received_at < NOW() - INTERVAL '30 days';

-- Find a reporter using existing users.username/discord_user_id, then inspect their reports:
-- SELECT d.received_at, d.operation, d.error_name, d.session_id, d.details
-- FROM user_history_diagnostics d JOIN users u ON u.id = d.user_id
-- WHERE u.username = 'the reported username' AND d.received_at >= NOW() - INTERVAL '30 days'
-- ORDER BY d.received_at DESC LIMIT 100;
