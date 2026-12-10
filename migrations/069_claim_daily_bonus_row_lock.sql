-- Stop two simultaneous daily-bonus claims from both paying.
--
-- claim_daily_bonus read the account's state and then updated it without holding a lock in between, so two
-- calls arriving together (a double click, two tabs, or the website and the Discord bot's /daily at the same
-- moment) could both see "not claimed yet" and both add credits. The only change below is FOR UPDATE on that
-- first read: the second call now waits for the first, then sees it was already claimed.
-- Same name, arguments, results, amounts and messages as before (taken from the live definition on 2026-11-13).
-- Safe to apply at any time; the previous definition is in migrations/006_update_daily_bonus_amounts.sql.
CREATE OR REPLACE FUNCTION public.claim_daily_bonus(p_user_id uuid)
 RETURNS TABLE(success boolean, credits_awarded integer, new_balance integer, streak integer, message text)
 LANGUAGE plpgsql
AS $function$
DECLARE
    v_last_bonus DATE;
    v_current_date DATE;
    v_current_credits INTEGER;
    v_new_streak INTEGER;
    v_bonus_amount INTEGER;  -- Daily bonus amount
BEGIN
    v_current_date := CURRENT_DATE;

    -- Get current user state, holding the row until this claim is decided
    SELECT credits, last_daily_bonus, daily_bonus_streak
    INTO v_current_credits, v_last_bonus, v_new_streak
    FROM users WHERE id = p_user_id
    FOR UPDATE;

    IF NOT FOUND THEN
        RETURN QUERY SELECT FALSE, 0, 0, 0, 'User not found'::TEXT;
        RETURN;
    END IF;

    -- Check if already claimed today
    IF v_last_bonus = v_current_date THEN
        RETURN QUERY SELECT FALSE, 0, v_current_credits, v_new_streak, 'Daily bonus already claimed today'::TEXT;
        RETURN;
    END IF;

    -- Calculate streak
    IF v_last_bonus = v_current_date - 1 THEN
        -- Consecutive day, increment streak
        v_new_streak := v_new_streak + 1;
    ELSE
        -- Streak broken, reset to 1
        v_new_streak := 1;
    END IF;

    v_bonus_amount := LEAST(30 + (v_new_streak - 1) * 10, 50);

    -- Update user credits and bonus tracking
    UPDATE users
    SET
        credits = credits + v_bonus_amount,
        last_daily_bonus = v_current_date,
        daily_bonus_streak = v_new_streak
    WHERE id = p_user_id
    RETURNING credits INTO v_current_credits;

    -- Record transaction
    INSERT INTO credit_transactions (user_id, amount, balance_after, transaction_type, description)
    VALUES (p_user_id, v_bonus_amount, v_current_credits, 'daily_bonus',
            'Daily bonus - Day ' || v_new_streak || ' streak');

    RETURN QUERY SELECT TRUE, v_bonus_amount, v_current_credits, v_new_streak, 'Daily bonus claimed!'::TEXT;
END;
$function$;
