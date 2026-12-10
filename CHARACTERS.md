# My Characters

My Characters keeps favorite images and reusable prompts close to the existing image and video generators. Saving is private and free. Loading a character opens a setup for review; it never submits a generation job or spends credits automatically.

## User workflow

- **Save a favorite:** history, the Characters page and the enlarged image open a compact save dialog. Give a new character a name, or add a look to an existing character. Prompt editing, look naming and model/LoRA settings are optional disclosures. The saved confirmation offers immediate creation or the character page. The enlarged image shows the save icon when its prompt is known (a fresh result or an image opened from history), not for an uploaded file or a character's own reference picture. Result tiles carry no save or download button; Download appears on them only when history cannot keep the images (an unsupported browser, or a failed save).
- **Reuse while creating:** the character picker beside the generator prompt searches character/look names and positive prompts across the full collection; empty search loads a default look and a search result loads that exact look without leaving the generator. The picker offers **Add to my prompt** (default, remembered per browser) and **Replace my prompt**:
  - *Add* puts the look's prompt in front of what is typed and leaves regions, dynamic prompts, hi-res, the reference image, seed and size alone. Tags the user already has are not repeated (plain prompts only). A second character swaps the first one's text when it is still in the prompt. The user's negative prompt is kept unless it is empty. A look that pins another model switches to it the way a manual model change does and brings its LoRAs first. A result longer than the prompt limit (8,000 characters, or 3,000 for a dynamic template) is refused and nothing changes.
  - *Replace* loads the whole saved setup: prompt, reference cleared, regions and dynamic prompts switched off, and for a look with a model its model, LoRAs, guidance and aspect ratio. The Characters page and "Use as reference" always replace; the save dialog's **Create with character** follows the picker's choice when used on the generator page.
  - **Undo** restores the generator setup from immediately before loading the character, including its reference image, mask and the character that was linked before. Loading and Undo are blocked while an image job is pending.
- **Try a new scene:** the character page puts **Create new image** and a temporary **Scene for this image** field first. This field starts empty and changes only the next handoff. Saving and editing a look use one character prompt, with no separate starting scene. Desktop places the gallery beside creation; mobile presents creation before the gallery.


- **Choose the default:** **Make default** selects the look used by the collection cover, picker and quick-create action. Removing it promotes the oldest remaining look. New characters start with their first image; older characters without an explicit selection fall back to their oldest image.
- **Edit or animate:** image editing starts with the saved picture as a reference; animation uses it as the first frame. Original image history remains independent of the character collection.

## Prompts, models and LoRAs

Legacy scene text is folded into the editable look prompt on read and when preparing a handoff. It is not discarded or prefilled as a new scene. Saving an edited look persists that combined prompt with an empty legacy `scene` field; the database needs no bulk rewrite. The API keeps accepting the legacy shape, with a combined prompt limit of 8,002 characters to fit the prior 6,000-character prompt plus separator and 2,000-character scene. Deploy the updated backend before the frontend so long legacy prompts can be resaved. No additional schema migration is needed for this simplification.

New saves default to **prompts only**. Loading them applies their positive/negative prompts while retaining the generator's current model, LoRAs, guidance and, for new images, size. Editing uses the saved image's aspect ratio. Older images can be saved even when their original checkpoint is retired.

Users may attach a model and up to three compatible LoRAs with strengths. The save dialog can copy an available source image's model and LoRAs. Attached setups restore the chosen model, LoRAs, guidance and aspect ratio; detaching the model also removes its LoRA attachment and returns to prompts only.

The server validates model-family compatibility and resolves LoRA identities from its catalog, never trusting client file paths. Unavailable attached models/LoRAs block image setup preparation until the user updates or detaches them. Animation can still use the saved image. Prompt-only recipes require no model-catalog lookup.

This feature adds no training, reference adapter or GPU-worker changes. Saved prompts and settings do not guarantee identical character appearance. Regional layouts are not saved with a look.

## API and storage

`characters.py` registers authenticated collection/detail, save, rename, delete, recipe-update, prepare and media routes using the existing database pool and authentication dependency. Each operation checks account ownership.

`PATCH /characters/{character_id}/default-look` accepts `{"image_id":"<saved-image-uuid>"}` and returns `{"id":"<character-uuid>","default_image_id":"<saved-image-uuid>"}`. Foreign/missing images return 404. Collection summaries and details return an effective `default_image_id`; legacy detail images are ordered default first; paginated detail includes the effective default even outside the first page. Parent locks serialize selection, adding and removal.

- Collections: no character or look count limits. New clients explicitly request pages of 40; old clients retain unpaged responses. The final-look requirement and per-image protections remain.
- Uploads: PNG/JPEG/WebP, at most 8 MiB and 16 million pixels. Private copies are normalized to WebP at up to 1536 pixels, with 320-pixel thumbnails and metadata removed.
- Database caps: 2 MiB per saved image and 128 KiB per thumbnail. Character lists/details and media use private, no-store responses.
- Saved media survives generation-job expiration and history removal. Deleting a character removes its saved copies and recipes, not original history. The final look can only be removed by deleting the character.

## Search, saving and recovery

The collection, generator picker, scoped look picker and save destination each keep one search field inside their existing interface. Typing waits 250 ms; stale responses are ignored, with clear/loading/empty/error/Retry and Load more states. Empty collection searches show default covers; nonempty searches label matching thumbnails **Character name · Look name**. Save destination returns distinct characters. Detail requests include the selected and effective default looks even outside the first page.

PostgreSQL uses an indexed `simple` text-search document per look. All entered word prefixes must match in the parent name plus that one look's name/positive prompt/legacy scene. Words never combine across siblings; negative prompts are excluded. Complete name matches rank before prompt-dependent matches, with weighted name terms and stable rank/creation/UUID cursors. Renaming a character refreshes every look's document; editing or adding a look refreshes only that look. Query-bound cursors cannot be reused across accounts or searches. There is no external search service.

Creation accepts an optional save-request UUID. The account lock and successful result are transactional, and retries reuse the original character/look IDs for 24 hours. Changed payloads with the same UUID return 409; a subsequently deleted result returns 410. The UI retains the form and retry UUID after ambiguous failures; content, image bytes or destination changes start a new attempt. Navigation/refresh guards cover dirty save, look edit and rename forms, including saves in flight. Cancel and Discard remain explicit actions. Drafts are not uploaded or persistently stored.

Unavailable saved settings offer **Edit saved look** and **Use prompts this time**. Prompt-only recovery retains current generator settings and leaves the saved recipe unchanged. Catalog errors offer Retry instead of claiming a saved model was deleted. New saves/edits allow at most three LoRAs; oversized legacy looks remain intact and explain the required removals before saving edits. Prepared recipes and all character route responses use private, no-store headers.

## Attribution and measurements

One account-scoped generator association supplies both the visible label and submission IDs. Ordinary edits retain it, and so does enlarging a picture that was made with the linked character; unrelated history/reference loads, full setup replacement, reset, unlink and account changes clear it. A submission snapshots the owner and exact look; pending-job recovery and generated-image metadata retain that snapshot. Saving an attributed image preselects its original character, with a searchable, editable destination and an explicit replacement choice if unavailable.

The backend validates optional character/look IDs against the submitting account. Invalid attribution is ignored; tracking failures roll back to a savepoint without failing an otherwise valid image job. History sync accepts these optional IDs while retaining old-client compatibility. Video handoffs still work; video revenue attribution is deferred.

Successful saves and loads are deduplicated operational events. Attributed image jobs have one durable row per job. The queue trigger records status/refund changes and deletion in the worker's transaction, even with no browser open. Cancellation records its subsequent refund before committing. A periodic backend reconciliation also runs before orphan cleanup. Usage records survive queue expiry and character deletion, while account deletion cascades. Tracking stores IDs, timestamps, queue type, cost and outcome, not duplicate prompts or images. Retry records expire after 24 hours; usage records have no automatic expiry in this release.

**Sources (migration 073).** A usage event can carry a `source`: the screen or button it came from. Saves send it as a top-level `source` next to the recipe; loads send it in the `/used` body. The server keeps only the values listed for that event type in `character_support.EVENT_SOURCES`. Anything else is stored as NULL and never causes an error, including a missing value from an older site version and every event from before this release. The source is not part of a save's retry fingerprint, so a retry that reports a different source returns the original IDs.

**Browser events.** `POST /characters/events` (signed-in, always 204) records four best-effort events with the body `{event_id, event_type, source?, character_id?, image_id?}`: `picker_opened`, `save_opened`, `animate_handoff` and `unlinked`. Any other type is ignored, so saves and loads can only be recorded by the server. The character and look are kept only when both belong to the caller; otherwise the event is stored without them. An account is limited to about 120 of these events an hour and 1,000 a day (extra ones are dropped silently), and a repeated event ID is stored once.

**Deploy order: migration 073 -> backend -> frontend.** If the backend arrives before the migration, saving and loading keep working and are still recorded, without a source; browser events are dropped and each event logs an error until the migration is applied. If the frontend arrives before the backend, saves and loads work as before (`source` is ignored) and `/characters/events` answers 405, which the site must ignore (it never waits on or reports these calls). The migration alone changes nothing for the old backend, and rolling the backend back afterwards is safe.

See [CHARACTER_USAGE.sql](CHARACTER_USAGE.sql) for read-only repeat-use, completed-job, net-credit and purchase queries, plus events by type and source and image jobs per load by source (these two need migration 073). These are observational cohorts, not evidence of incremental traffic or revenue. Browser events may be lost when a client goes offline; durable server job outcomes are the stronger completion measure.

## Rollout and rollback

See [CHARACTER_ROLLOUT.md](CHARACTER_ROLLOUT.md) for migration -> backend -> frontend deployment, schema checks and rollback. The existing default-look column is a prerequisite, not a new feature migration. No production deployment or persistent migration is performed in this implementation pass.

## Validation

The final validation passed **146 focused Angular tests, 21 character API/input tests, 3 attribution API tests, 2 history-blob regression tests and 6 real PostgreSQL integration tests**, plus the Angular production build and TypeScript spec compilation. The build retains the existing admin CSS budget and jszip CommonJS warnings.

Focused Angular tests cover character workflows, attribution payloads, credit estimates, pending recovery and video handoffs. Backend API tests and opt-in real PostgreSQL tests cover unlimited collections, indexed prefix searches, exact-look selection, default/deletion behavior, ownership, retry expiry/conflicts, legacy LoRAs, prompt-only recovery, durable outcomes and the measurement queries. PostgreSQL tests use connection-local TEMP tables and verify their persistence mode before use. They never change persistent users, images, credits or queues.

Chrome checks include desktop 1440x1050 and mobile 390x844 in Sonic Blue and Navy. Screenshots verify the compact collection/pickers and creation-first detail. Browser fixtures validate search-to-exact-look handoffs and dirty-form navigation guards; unit fixtures inspect outgoing generation payloads and estimates. No real GPU generation or training jobs are submitted.

From `mobiansBackend`:

```powershell
../.venv/Scripts/python.exe -m unittest discover -s tests -p test_characters.py -v
../.venv/Scripts/python.exe -m unittest discover -s tests -p test_character_attribution.py -v
$env:MOBIANS_CHARACTER_TEST_DB='1'
../.venv/Scripts/python.exe -m unittest discover -s tests -p test_characters_postgres.py -v
```

`tests/serve_characters_preview.py` serves real character routes over the isolated TEMP schema, with fixture ancillary APIs and loopback-only port 8001. It requires the same explicit database opt-in. Its fixture authentication is for local QA only; never deploy this app. Stopping it closes the connection and removes temporary data.

From `mobians.ai_angular`:

```powershell
node node_modules/@angular/cli/bin/ng.js build --configuration=production
node node_modules/typescript/bin/tsc --noEmit -p tsconfig.spec.json
node node_modules/@angular/cli/bin/ng.js test --watch=false --browsers=ChromeHeadlessCI --include=src/app/characters/*.spec.ts --include=src/app/home/options/options.component.spec.ts --include=src/app/home/options/loras-panel/loras-panel.component.spec.ts --include=src/app/home/image-grid/image-grid.component.spec.ts --include=src/app/home/options/image-history-panel/image-history-panel.component.spec.ts --include=src/app/video/video.component.spec.ts
```

## Adoption evaluation

[CHARACTER_ADOPTION_BASELINE.md](../CHARACTER_ADOPTION_BASELINE.md) is the historical pre-instrumentation snapshot. New releases use [CHARACTER_USAGE.sql](CHARACTER_USAGE.sql). Record the release/exposure date alongside results; there is no retrospective backfill of loads or expired jobs. Compare complete periods and account for self-selection, free usage, refunds and the separate video launch. Neither saves nor observational purchase activity alone demonstrates a revenue effect.
