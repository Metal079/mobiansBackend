-- Migration: Add job/image lookup index for image hash persistence
-- Date: 2026-05-25
-- Run outside a transaction because CREATE INDEX CONCURRENTLY cannot run inside one.

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_hashes_job_id_finished_images_index
    ON hashes(job_id, finished_images_index);