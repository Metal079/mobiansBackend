-- Migration: Allow multiple sessions per user
-- Date: 2024-12-13
-- Description: Removes the unique constraint on user_id in user_sessions table
--              to allow users to be logged in from multiple devices simultaneously.

-- First, check if the user_sessions table exists and create it if not
CREATE TABLE IF NOT EXISTS user_sessions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token VARCHAR(255) NOT NULL UNIQUE,
    expires_at TIMESTAMP WITH TIME ZONE NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    
    -- Optional: track device/browser info for user session management
    user_agent TEXT,
    ip_address VARCHAR(45)
);

-- Create index on user_id for faster lookups (non-unique to allow multiple sessions)
CREATE INDEX IF NOT EXISTS idx_user_sessions_user_id ON user_sessions(user_id);

-- Create index on token for authentication lookups
CREATE INDEX IF NOT EXISTS idx_user_sessions_token ON user_sessions(token);

-- Create index on expires_at for cleanup queries
CREATE INDEX IF NOT EXISTS idx_user_sessions_expires_at ON user_sessions(expires_at);

-- Drop the unique constraint on user_id if it exists
-- (This is the key change - allows multiple sessions per user)
DO $$ 
BEGIN
    -- Try to drop the unique constraint if it exists (check various possible names)
    IF EXISTS (
        SELECT 1 FROM pg_constraint 
        WHERE conname = 'user_sessions_user_id_key' 
        AND conrelid = 'user_sessions'::regclass
    ) THEN
        ALTER TABLE user_sessions DROP CONSTRAINT user_sessions_user_id_key;
        RAISE NOTICE 'Dropped unique constraint user_sessions_user_id_key';
    END IF;
    
    IF EXISTS (
        SELECT 1 FROM pg_constraint 
        WHERE conname = 'user_sessions_user_id_unique' 
        AND conrelid = 'user_sessions'::regclass
    ) THEN
        ALTER TABLE user_sessions DROP CONSTRAINT user_sessions_user_id_unique;
        RAISE NOTICE 'Dropped unique constraint user_sessions_user_id_unique';
    END IF;
    
    -- Also check for a unique index
    IF EXISTS (
        SELECT 1 FROM pg_indexes 
        WHERE tablename = 'user_sessions' 
        AND indexname = 'user_sessions_user_id_idx'
        AND indexdef LIKE '%UNIQUE%'
    ) THEN
        DROP INDEX IF EXISTS user_sessions_user_id_idx;
        RAISE NOTICE 'Dropped unique index on user_id';
    END IF;
END $$;

-- Clean up any expired sessions
DELETE FROM user_sessions WHERE expires_at < NOW();

-- Add comment explaining the table design
COMMENT ON TABLE user_sessions IS 'Stores session tokens for user authentication. Multiple sessions per user are allowed for multi-device support.';
