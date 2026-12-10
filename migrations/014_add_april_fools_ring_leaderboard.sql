-- Migration: Add April Fools ring collection leaderboard
-- Date: 2026-03-31
-- Description: Creates a table to track ring collections for the April Fools mini-game

CREATE TABLE IF NOT EXISTS april_fools_rings (
    user_id UUID PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    rings_collected INTEGER NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_april_fools_rings_collected ON april_fools_rings (rings_collected DESC);
