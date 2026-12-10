-- Where My Characters is used from: a "source" on usage events, and four new event types.
--
-- character_usage_events (migration 039) recorded saves and loads only. This adds
--   * source: which button or screen the event came from (generator picker, save dialog, character page ...).
--     NULL for everything recorded before this release and for older site versions that do not send it.
--   * four event types written by POST /characters/events: picker_opened, save_opened, animate_handoff,
--     unlinked. They may have no character or look (the picker was opened but nothing was chosen), so
--     character_id and image_id become nullable. Saves and loads must still carry both ids; the second
--     CHECK below keeps that rule.
--
-- Additive and instant: no rewrite, no new index, no data change. Each ALTER needs the table lock for a
-- moment (lock_timeout makes it give up after 3 seconds instead of queueing behind a long transaction;
-- just run it again). VALIDATE reads the existing rows once (about 13,500 on 2026-11-18).
-- Safe to re-run: every step is IF [NOT] EXISTS, a no-op the second time, or drops and re-adds the same
-- constraint in one statement, so the table is never without its CHECK.
-- Deploy order: this migration -> backend -> frontend. A backend that arrives first keeps working (saves
-- and loads are recorded without a source, the new event types are dropped) and logs an error per event.
-- Old backend code keeps working after this migration: it never writes source and always writes both ids.
-- Table names are unqualified on purpose: the opt-in PostgreSQL tests run this file against TEMP tables.
SET lock_timeout = '3s';

ALTER TABLE character_usage_events ADD COLUMN IF NOT EXISTS source text;
ALTER TABLE character_usage_events ALTER COLUMN character_id DROP NOT NULL;
ALTER TABLE character_usage_events ALTER COLUMN image_id DROP NOT NULL;

-- Same constraint name as the one migration 039 created (confirmed on production), with the new types added.
ALTER TABLE character_usage_events
    DROP CONSTRAINT IF EXISTS character_usage_events_event_type_check,
    ADD CONSTRAINT character_usage_events_event_type_check
        CHECK (event_type IN ('character_saved', 'look_saved', 'loaded',
                              'picker_opened', 'save_opened', 'animate_handoff', 'unlinked')) NOT VALID;
ALTER TABLE character_usage_events VALIDATE CONSTRAINT character_usage_events_event_type_check;

-- Saves and loads always name the character and the look, exactly as the NOT NULL columns required before.
ALTER TABLE character_usage_events
    DROP CONSTRAINT IF EXISTS character_usage_events_ids_check,
    ADD CONSTRAINT character_usage_events_ids_check
        CHECK (event_type NOT IN ('character_saved', 'look_saved', 'loaded')
               OR (character_id IS NOT NULL AND image_id IS NOT NULL)) NOT VALID;
ALTER TABLE character_usage_events VALIDATE CONSTRAINT character_usage_events_ids_check;

-- If the original CHECK had a different name somewhere, the DROP above did nothing and the old rule would
-- still reject the new event types. Stop here instead of leaving that unnoticed.
DO $$
DECLARE
    leftover text;
BEGIN
    SELECT string_agg(conname::text, ', ') INTO leftover
    FROM pg_constraint
    WHERE conrelid = to_regclass('character_usage_events')
      AND contype = 'c'
      AND conname NOT IN ('character_usage_events_event_type_check', 'character_usage_events_ids_check')
      AND pg_get_constraintdef(oid) LIKE '%event_type%';
    IF leftover IS NOT NULL THEN
        RAISE EXCEPTION 'character_usage_events still has another CHECK on event_type (%). Drop it, then run 073 again.', leftover;
    END IF;
END $$;

-- Check afterwards:
-- SELECT conname, convalidated, pg_get_constraintdef(oid) FROM pg_constraint
--  WHERE conrelid = 'character_usage_events'::regclass AND contype = 'c';
-- SELECT column_name, is_nullable FROM information_schema.columns
--  WHERE table_name = 'character_usage_events' AND column_name IN ('source', 'character_id', 'image_id');

-- Rollback is not needed for an application rollback (old code is unaffected). To remove it completely,
-- delete the rows old code could not have written first:
-- DELETE FROM character_usage_events WHERE event_type NOT IN ('character_saved', 'look_saved', 'loaded');
-- ALTER TABLE character_usage_events
--     DROP CONSTRAINT character_usage_events_ids_check,
--     DROP CONSTRAINT character_usage_events_event_type_check,
--     ADD CONSTRAINT character_usage_events_event_type_check
--         CHECK (event_type IN ('character_saved', 'look_saved', 'loaded')),
--     ALTER COLUMN character_id SET NOT NULL, ALTER COLUMN image_id SET NOT NULL,
--     DROP COLUMN source;
