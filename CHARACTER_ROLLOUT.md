# My Characters production rollout

This pass prepares code and additive migrations only. No production deployment, persistent migration, real generation, spending, training or GPU change is included.

## Before deployment

The current database already has `user_characters.default_image_id` from migration 038 (read-only inspection, September 6, 2026). Do not repeat the old assumption that this column is missing. Verify each target environment independently:

```sql
SELECT table_name,column_name,data_type FROM information_schema.columns
WHERE table_schema='public' AND (
  (table_name='user_characters' AND column_name='default_image_id') OR
  (table_name='generation_queue' AND column_name IN ('id','status','refunded'))
);
SELECT to_regclass('public.user_characters'),to_regclass('public.user_character_images'),
       to_regclass('public.character_save_requests'),to_regclass('public.character_job_usage');
```

Take the normal database backup and preserve the current backend/frontend artifacts for rollback. On a new environment apply 037 then 038 first. Existing default choices must be retained. Do not deploy `tests/serve_characters_preview.py`; its authentication and ancillary APIs are local fixtures.

## Deploy in this order

1. **Migrations:** apply `039_character_production_readiness.sql`, `040_character_job_outcomes.sql`, then `041_character_history_attribution.sql`, each transactionally. Migration 039 backfills a weighted search document and creates the GIN index, retry and usage tables. Migration 040 installs a queue status/refund/delete trigger. Migration 041 adds nullable history attribution columns. The ordinary index build takes a write lock; schedule the migration for a quiet period, set a lock timeout and retry if it cannot obtain the lock. These scripts are additive and safe to repeat.
2. **Backend:** deploy `backend.py`, `characters.py`, `character_queries.py` and `character_support.py` with the existing dependencies/model configuration. The same worker binaries continue operating; no worker or GPU configuration change is needed. Verify startup and the character outcome reconciliation task. Older frontend clients still receive their unpaged collection/detail API shape; missing request UUIDs and attribution IDs remain accepted.
3. **Search reconciliation:** after all old API instances have drained, rerun only the search-document `UPDATE` at the start of migration 039. This covers writes from old backend instances during a rolling deployment. New backend writes maintain the document. Do not deploy the frontend until this finishes.
4. **Frontend:** deploy the compiled Angular production artifact. New clients explicitly send `page_size=40` and use server search. Pagination limits downloads, never saves. Use normal cache invalidation for the application shell.

## Verify before broad exposure

```sql
SELECT indexname FROM pg_indexes
WHERE schemaname='public' AND indexname='idx_character_look_search';
SELECT tgname,tgenabled FROM pg_trigger
WHERE tgrelid='public.generation_queue'::regclass AND tgname='character_job_outcome';
SELECT column_name FROM information_schema.columns
WHERE table_schema='public' AND table_name='user_synced_images'
  AND column_name IN ('character_id','character_look_id');
SELECT count(*) AS stale_search_documents
FROM public.user_character_images i JOIN public.user_characters c ON c.id=i.character_id
WHERE i.search_document IS DISTINCT FROM (
  setweight(to_tsvector('simple',c.name || ' ' || coalesce(i.recipe->>'label','')),'A') ||
  setweight(to_tsvector('simple',coalesce(i.recipe->>'appearance','') || ' ' || coalesce(i.recipe->>'scene','')),'B')
);
```

Use a designated test account for saving, reloading, changing/removing a default, exact look search, destination search, guarded edits, retry UUIDs, model/LoRA recovery, prompt-only reuse and video handoffs. Inspect `Cache-Control: private, no-store` on success and error responses, including `/prepare`. The local validation fixture intentionally creates no generation route. Test outgoing generation requests with fixtures; production generation is not authorized by this implementation plan.

Watch character search latency/errors, save conflicts, retry-table expiry, saved image bytes, usage write failures and pending outcome age. A count cap is not a substitute for image-size protections. If catalog requests fail, confirm users see Retry rather than a retired-model message. Record the release time so pre-release gaps are not mistaken for non-use.

## Rollback

Restore the previous frontend and backend together, retaining all additive schema, default choices and saved data. Do not drop tables, columns or indexes as part of an application rollback. The queue trigger may remain installed with old application/worker code and continues updating already-attributed jobs; old code creates no new attributed rows. New-client requests require the new backend, so rolling back only the API while leaving the new frontend active is unsupported.

After rollback, check legacy collection/detail responses, save/read/default behavior, queue status updates, and refunds. Old UI/backend artifacts may reintroduce their old count controls; existing data must still be preserved. Reapplying the new release requires the search reconciliation step because old backend writes do not maintain the new index document. Durable usage records remain available, with a clearly marked measurement gap while old application code is active.
