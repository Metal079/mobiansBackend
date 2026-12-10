-- Migration: Add similarity lookup index for perceptual hashes
-- Date: 2026-05-25
-- Run outside a transaction because CREATE INDEX CONCURRENTLY cannot run inside one.

CREATE EXTENSION IF NOT EXISTS bktree;

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_hashes_hash_bktree
    ON hashes USING spgist (hash bktree_ops);