-- Migration: Add ordering index for synced image metadata queries
-- Date: 2026-06-26
--
-- Run outside a transaction because CREATE INDEX CONCURRENTLY cannot run inside one.
-- This supports:
--   WHERE user_id = ?
--   ORDER BY sync_priority DESC, created_at DESC

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_synced_images_user_priority_created
    ON user_synced_images(user_id, sync_priority DESC, created_at DESC);
