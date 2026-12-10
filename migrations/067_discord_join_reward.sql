-- One-time credits for being in the Mobians Discord server with a Discord account connected.
-- Apply before deploying the backend or bot that grant it (they treat a missing function as "not available"
-- and never fail a sign-in over it).
--
-- One reward per website account and one per Discord account, enforced here, so the backend (at Discord
-- sign-in or when a Discord account is connected) and the bot (when a member joins) can both call the same
-- function without ever paying twice. The amount lives in the function so the two cannot drift apart.
CREATE TABLE IF NOT EXISTS discord_join_rewards (
    user_id UUID PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    discord_user_id VARCHAR(255) NOT NULL UNIQUE,
    credits INTEGER NOT NULL,
    source VARCHAR(32) NOT NULL,                  -- 'login', 'link' or 'bot_join': what noticed the membership
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Call only after server membership has been confirmed with Discord.
-- Returns granted = FALSE (and the unchanged balance) when the account or the Discord account already had
-- the reward, or when that Discord account is not the one connected to this website account.
CREATE OR REPLACE FUNCTION claim_discord_join_reward(p_user_id UUID, p_discord_user_id TEXT, p_source TEXT DEFAULT 'login')
RETURNS TABLE(granted BOOLEAN, credits_awarded INTEGER, new_balance INTEGER)
LANGUAGE plpgsql
AS $function$
DECLARE
    v_amount CONSTANT INTEGER := 100;
    v_balance INTEGER;
BEGIN
    -- Lock the account row: two sign-ins at the same moment are handled one after the other.
    SELECT credits INTO v_balance FROM users
    WHERE id = p_user_id AND discord_user_id = p_discord_user_id
    FOR UPDATE;
    IF NOT FOUND THEN
        RETURN QUERY SELECT FALSE, 0, COALESCE((SELECT credits FROM users WHERE id = p_user_id), 0);
        RETURN;
    END IF;

    INSERT INTO discord_join_rewards (user_id, discord_user_id, credits, source)
    VALUES (p_user_id, p_discord_user_id, v_amount, COALESCE(NULLIF(p_source, ''), 'login'))
    ON CONFLICT DO NOTHING;
    IF NOT FOUND THEN
        RETURN QUERY SELECT FALSE, 0, v_balance;
        RETURN;
    END IF;

    UPDATE users SET credits = credits + v_amount WHERE id = p_user_id RETURNING credits INTO v_balance;
    INSERT INTO credit_transactions (user_id, amount, balance_after, transaction_type, description)
    VALUES (p_user_id, v_amount, v_balance, 'discord_join_bonus', 'Joined the Mobians Discord');

    RETURN QUERY SELECT TRUE, v_amount, v_balance;
END;
$function$;

-- Rewards granted per day, and by what noticed them:
-- SELECT created_at::date AS day, source, COUNT(*) FROM discord_join_rewards GROUP BY 1, 2 ORDER BY 1 DESC, 2;

-- Rollback: DROP FUNCTION claim_discord_join_reward(UUID, TEXT, TEXT); DROP TABLE discord_join_rewards;
