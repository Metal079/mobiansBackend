-- Migration: Create users and credits system
-- Date: 2024-12-04
-- Description: Creates the users table, credit_transactions table, and adds user_id to generation_queue

-- Enable UUID extension if not already enabled
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- ============================================
-- USERS TABLE
-- ============================================
CREATE TABLE IF NOT EXISTS users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    
    -- OAuth identifiers (one or both may be set)
    discord_user_id VARCHAR(255) UNIQUE,
    google_user_id VARCHAR(255) UNIQUE,
    
    -- User info
    email VARCHAR(255),
    username VARCHAR(255),
    display_name VARCHAR(255),
    avatar_url TEXT,
    
    -- Credits system
    credits INTEGER NOT NULL DEFAULT 100,  -- 100 free credits on signup
    
    -- Daily bonus tracking
    last_daily_bonus DATE,  -- Date when last daily bonus was claimed
    daily_bonus_streak INTEGER NOT NULL DEFAULT 0,  -- Consecutive days claimed
    
    -- Metadata
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    last_login_at TIMESTAMP WITH TIME ZONE,
    
    -- Flags
    is_banned BOOLEAN NOT NULL DEFAULT FALSE,
    ban_reason TEXT,
    
    -- Constraints
    CONSTRAINT check_at_least_one_provider CHECK (
        discord_user_id IS NOT NULL OR google_user_id IS NOT NULL
    )
);

-- Indexes for OAuth lookups
CREATE INDEX IF NOT EXISTS idx_users_discord_id ON users(discord_user_id) WHERE discord_user_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_users_google_id ON users(google_user_id) WHERE google_user_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_users_email ON users(email) WHERE email IS NOT NULL;

-- ============================================
-- CREDIT TRANSACTIONS TABLE
-- ============================================
CREATE TABLE IF NOT EXISTS credit_transactions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    
    -- Transaction details
    amount INTEGER NOT NULL,  -- Positive for credits gained, negative for credits spent
    balance_after INTEGER NOT NULL,  -- Balance after this transaction
    
    -- Transaction type
    transaction_type VARCHAR(50) NOT NULL,
    -- Possible types:
    -- 'signup_bonus' - Initial 100 credits on account creation
    -- 'daily_bonus' - Daily 15 credits
    -- 'generation_sd15' - SD1.5 generation (-2 credits)
    -- 'generation_sdxl' - SDXL generation (-5 credits)
    -- 'purchase' - Bought credits
    -- 'refund' - Refund for failed generation
    -- 'admin_adjustment' - Manual admin adjustment
    -- 'promo' - Promotional credits
    
    -- Optional references
    job_id UUID,  -- Link to generation_queue if applicable
    description TEXT,  -- Human-readable description
    
    -- Metadata
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    
    -- For purchases
    payment_provider VARCHAR(50),  -- 'stripe', 'paypal', etc.
    payment_reference VARCHAR(255)  -- External payment ID
);

-- Indexes for transaction lookups
CREATE INDEX IF NOT EXISTS idx_credit_transactions_user_id ON credit_transactions(user_id);
CREATE INDEX IF NOT EXISTS idx_credit_transactions_created_at ON credit_transactions(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_credit_transactions_type ON credit_transactions(transaction_type);
CREATE INDEX IF NOT EXISTS idx_credit_transactions_job_id ON credit_transactions(job_id) WHERE job_id IS NOT NULL;

-- ============================================
-- ADD USER_ID TO GENERATION_QUEUE
-- ============================================
-- Note: Run this only if the column doesn't exist
DO $$ 
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns 
        WHERE table_name = 'generation_queue' AND column_name = 'user_id'
    ) THEN
        ALTER TABLE generation_queue ADD COLUMN user_id UUID REFERENCES users(id) ON DELETE SET NULL;
    END IF;
    
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns 
        WHERE table_name = 'generation_queue' AND column_name = 'queue_type'
    ) THEN
        ALTER TABLE generation_queue ADD COLUMN queue_type VARCHAR(20) NOT NULL DEFAULT 'free';
    END IF;
    
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns 
        WHERE table_name = 'generation_queue' AND column_name = 'credit_cost'
    ) THEN
        ALTER TABLE generation_queue ADD COLUMN credit_cost INTEGER NOT NULL DEFAULT 0;
    END IF;
END $$;

-- Index for user job lookups
CREATE INDEX IF NOT EXISTS idx_generation_queue_user_id ON generation_queue(user_id) WHERE user_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_generation_queue_queue_type ON generation_queue(queue_type);

-- ============================================
-- HELPER FUNCTIONS
-- ============================================

-- Function to update updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Trigger for users table
DROP TRIGGER IF EXISTS trigger_users_updated_at ON users;
CREATE TRIGGER trigger_users_updated_at
    BEFORE UPDATE ON users
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- ============================================
-- FUNCTION: Claim daily bonus
-- ============================================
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
    v_bonus_amount INTEGER := 15;  -- Daily bonus amount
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

-- ============================================
-- FUNCTION: Deduct credits for generation
-- ============================================
CREATE OR REPLACE FUNCTION deduct_credits(
    p_user_id UUID,
    p_amount INTEGER,
    p_transaction_type VARCHAR(50),
    p_job_id UUID DEFAULT NULL,
    p_description TEXT DEFAULT NULL
)
RETURNS TABLE(
    success BOOLEAN,
    new_balance INTEGER,
    message TEXT
) AS $$
DECLARE
    v_current_credits INTEGER;
BEGIN
    -- Get current credits with row lock
    SELECT credits INTO v_current_credits
    FROM users WHERE id = p_user_id
    FOR UPDATE;
    
    IF NOT FOUND THEN
        RETURN QUERY SELECT FALSE, 0, 'User not found'::TEXT;
        RETURN;
    END IF;
    
    -- Check sufficient balance
    IF v_current_credits < p_amount THEN
        RETURN QUERY SELECT FALSE, v_current_credits, 'Insufficient credits'::TEXT;
        RETURN;
    END IF;
    
    -- Deduct credits
    UPDATE users
    SET credits = credits - p_amount
    WHERE id = p_user_id
    RETURNING credits INTO v_current_credits;
    
    -- Record transaction
    INSERT INTO credit_transactions (user_id, amount, balance_after, transaction_type, job_id, description)
    VALUES (p_user_id, -p_amount, v_current_credits, p_transaction_type, p_job_id, p_description);
    
    RETURN QUERY SELECT TRUE, v_current_credits, 'Credits deducted successfully'::TEXT;
END;
$$ LANGUAGE plpgsql;

-- ============================================
-- FUNCTION: Refund credits for failed generation
-- ============================================
CREATE OR REPLACE FUNCTION refund_credits(
    p_user_id UUID,
    p_amount INTEGER,
    p_job_id UUID,
    p_reason TEXT DEFAULT 'Generation failed'
)
RETURNS TABLE(
    success BOOLEAN,
    new_balance INTEGER
) AS $$
DECLARE
    v_current_credits INTEGER;
BEGIN
    UPDATE users
    SET credits = credits + p_amount
    WHERE id = p_user_id
    RETURNING credits INTO v_current_credits;
    
    IF NOT FOUND THEN
        RETURN QUERY SELECT FALSE, 0;
        RETURN;
    END IF;
    
    -- Record refund transaction
    INSERT INTO credit_transactions (user_id, amount, balance_after, transaction_type, job_id, description)
    VALUES (p_user_id, p_amount, v_current_credits, 'refund', p_job_id, p_reason);
    
    RETURN QUERY SELECT TRUE, v_current_credits;
END;
$$ LANGUAGE plpgsql;

-- ============================================
-- SAMPLE DATA (Optional - for testing)
-- ============================================
-- Uncomment to insert test data:
-- INSERT INTO users (discord_user_id, username, display_name, credits) 
-- VALUES ('123456789', 'testuser', 'Test User', 100);
