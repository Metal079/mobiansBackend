-- Migration: Add base_model column to lora_suggestions
-- Created: 2024-12-13

-- Add base_model column for tracking which base model the LoRA is for
ALTER TABLE lora_suggestions 
ADD COLUMN IF NOT EXISTS base_model VARCHAR(50);

-- Add display_name column to lora_metadata for admin-editable display names
ALTER TABLE lora_metadata 
ADD COLUMN IF NOT EXISTS display_name VARCHAR(255);

-- Add comment
COMMENT ON COLUMN lora_suggestions.base_model IS 'Base model type: Pony, SD 1.5, Illustrious, etc.';
COMMENT ON COLUMN lora_metadata.display_name IS 'Admin-editable display name for the LoRA';
