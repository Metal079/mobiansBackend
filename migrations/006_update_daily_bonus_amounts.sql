-- Update daily bonus schedule:
-- Day 1: 30 credits
-- +10 credits per consecutive day
-- Cap at 50 credits/day

CREATE OR REPLACE FUNCTION claim_daily_bonus(p_user_id UUID)
RETURNS TABLE(
    success BOOLEAN,
    credits_awarded INTEGER,
    new_balance INTEGER,
    streak INTEGER,
    message TEXT
) AS $$
DECLARE
    v_last_bonus DATE;
    v_current_date DATE;
    v_current_credits INTEGER;
    v_new_streak INTEGER;
    v_bonus_amount INTEGER;
BEGIN
    v_current_date := CURRENT_DATE;
    
    -- Get current user state
    SELECT credits, last_daily_bonus, daily_bonus_streak
    INTO v_current_credits, v_last_bonus, v_new_streak
    FROM users WHERE id = p_user_id;
    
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
    
    -- Bonus amount based on streak (cap at 50/day)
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
$$ LANGUAGE plpgsql;
