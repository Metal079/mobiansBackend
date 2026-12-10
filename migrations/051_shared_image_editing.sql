-- Keep the editing contract independent of a model family.
ALTER TABLE generation_queue ADD COLUMN IF NOT EXISTS edit_input JSONB;
-- Accommodate the earlier local Qwen experiment without requiring its column.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM information_schema.columns
               WHERE table_schema = 'public' AND table_name = 'generation_queue' AND column_name = 'qwen_input') THEN
        EXECUTE 'UPDATE generation_queue SET edit_input = qwen_input WHERE edit_input IS NULL AND qwen_input IS NOT NULL';
    END IF;
END $$;
