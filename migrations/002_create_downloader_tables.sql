-- Migration: Add download tracking columns to lora_suggestions
-- Created: 2024-12-12

-- Add error_message column for tracking download failures
ALTER TABLE lora_suggestions 
ADD COLUMN IF NOT EXISTS error_message TEXT;

-- Add last_updated_date for tracking when the record was last modified
ALTER TABLE lora_suggestions 
ADD COLUMN IF NOT EXISTS last_updated_date TIMESTAMP WITH TIME ZONE DEFAULT NOW();

-- Status values: 'pending', 'approved', 'downloading', 'downloaded', 'failed', 'rejected', 'duplicate'

-- Add comment
COMMENT ON COLUMN lora_suggestions.error_message IS 'Error message if download failed';
COMMENT ON COLUMN lora_suggestions.last_updated_date IS 'Timestamp of last status change';
COMMENT ON COLUMN lora_suggestions.status IS 'Status: pending, approved, downloading, downloaded, failed, rejected, duplicate';
