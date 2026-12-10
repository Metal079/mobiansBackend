# Production image editing — FLUX.2 klein 4B

The shared editor uses the official distilled **FLUX.2 klein 4B BF16** weights,
4 steps, CFG 1, one output, and approximately one megapixel. Native Diffusers
`Flux2KleinPipeline` runs inside the main image worker's existing environment on
both configured GPUs. The verified 4B revision is
`e7b7dc27f91deacad38e78976d1f2b499d76a294`.
[Official model and Apache-2.0 license](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B).

## Entry points and behavior

- Image has separate **Generate** and **Edit** sections, following the Video
  section's mode controls. The editor opens inline under Image. Contextual
  image/history/Characters actions open the same editor in a dialog. Klein is
  excluded from the regular model selector.
- The editor always requires a base image. Text-to-image is neither exposed nor
  accepted by the API or Klein 4B worker. Output dimensions follow the base image.
- Existing images, uploads, history and the selected character look can open
  the same editor. Main-generator prompt, model and LoRAs are preserved.
- Use one main image and up to two supplementary references. Painted selections
  are composited after inference to preserve all unselected source pixels at
  working resolution; Klein does not receive a native inpainting mask.
- Results are PNGs. Comparison, retry, edit-again, downloads and history remain.
- Saving a character edit creates a new look. The source appearance recipe is
  reviewed separately from edit provenance; original/default looks remain intact.

## Access, routing and pricing

All signed-in, non-banned accounts can use the editor. No tester allowlist or
`image_edit_evaluation.json` is consulted. The `is_active` row of the site's
editor is the availability switch; today that is Klein's (see "Which editor the
site uses" below). Historical Qwen/9B results remain owner-scoped,
but new requests for those retired IDs are rejected before charging or enqueueing.

Free queue: **0 credits**. Priority: **20 credits per output**, including
references and masks. The database remains the price source. Stale price quotes
are rejected before deduction. Atomic credit deduction, cancellation refunds and
failed-job refunds use the existing paths. Editing jobs always have
`is_dev_job=false`, including when a stale client submits true.

The editor does not expose LoRAs, negative prompting, denoise strength, regional
prompting, prompt enhancement or hires controls. The ordinary generator and its
default model remain separate.

## Release order

1. Ensure migrations 050–054 have run, then apply
   [055_klein4b_production.sql](migrations/055_klein4b_production.sql).
   It enables 4B at 20 credits and disables 9B/Qwen catalog rows.
2. Keep only 4B enabled among the editing entries in the worker's
   `D:/mobians_api/generator_model_config.py`. Finish any queued retired-model
   requests before removing their worker registration.
3. Drain each affected GPU worker and restart its existing Task Scheduler supervisor. Do not launch
   another inference process on the GPU while the worker is running.
4. Deploy the API and Angular production build together through the existing
   deployment workflow. The editor service selects only active 4B capabilities.
   Existing API/frontend workflows publish pushes to main; do not publish
   unrelated workspace changes as part of this release.
5. Verify authenticated catalog, rejection of text-only requests, edit/reference/mask paths,
   20-credit priority cancellation/refund, Characters save/reopen, and normal
   worker generation after editing.

The development server and local production build are separate from the
published Azure website. Applying the database migration and restarting the
worker do not deploy the frontend or API.

## Operation and rollback

The workers are Task Scheduler `\\Mobians\\gpu0` and `\\Mobians\\gpu1`.
Their commands use `--job-env all`, which accepts production-routed requests.
Klein uses the same bounded model cache as ordinary generation; unused models
are fully unloaded when space is needed and reloaded on demand. It does not
spawn an editing child. The existing main environment was validated against the
isolated Klein reference with pixel-identical output; no dependency upgrade was
needed. The legacy `requirements-image-edit.txt` remains for research scripts.
There is no job-count restart. Windows allocator purging and model eviction
reclaim memory; supervisor recovery remains for genuine failures or unreclaimable
memory pressure. Drain first when deliberately replacing a running worker.

To disable new editing work, set the 4B row's `is_active=false`. This hides
the editor from refreshed catalogs and rejects new submissions; owners can still
retrieve existing results and cancel pending jobs. Allow already queued jobs to
finish before stopping the worker. Do not reactivate Qwen or 9B as a production
fallback. Model checkpoints were retained on disk for reproducibility.

## Which editor the site uses (Klein or MiniMax H3 Image)

**State since 2026-12-05 07:21 UTC: MiniMax H3 Image is the site's editor.** The API release, migration 074, the site release and a worker serving H3 for visitors (the Linux PC "maingear", beside novaAnimeAM_v40) are all in place. To go back to Klein: `python ops/set_site_editor.py FLUX.2-klein-4B --apply` (immediate; Klein is still enabled on the Windows PC's 4090). What follows describes the switch and the order it needs.

Built 2026-12-05; nothing of it is applied. Today Klein's row is active and H3 has no
row, so until the switch below nothing here changes anything.

The site's editor is the first of `image_edit.SITE_EDITORS` (MiniMax H3 Image, then
FLUX.2 klein 4B) whose row in `generation_models` is active. Only that editor is listed
in the catalog and takes visitors' jobs: charged its row's price on the Priority queue,
free on the Free queue, always `is_dev_job=false`. A job for the other editor is refused
before any charge with "This editing model is no longer in use. Refresh the page to use
the current editor." With neither row active editing is switched off: the editor leaves
refreshed catalogs and new jobs get a 503. Finished results stay retrievable either way.

MiniMax H3 Image as the site's editor: 6 steps, about 4 MP, image 1 plus up to three
more pictures, a choice of result shape, Extend, editing from the picture without the
site's mark, and Prompt Enhancement ticked by default (a visitor can untick it; an API
client that does not send `enhance_prompt` gets no rewrite). Its catalog fields are the
ones under "What an editor can do" below. The site reads which editor is the site's
from the catalog (the one editing model without `evaluation_only`), so it follows the
switch without a release.

**The switch** is one command, run with the backend's Python from this folder. Without
`--apply` it only shows what would change:

    python ops/set_site_editor.py                           # which editor the site uses now
    python ops/set_site_editor.py MiniMax-H3-Image --apply
    python ops/set_site_editor.py FLUX.2-klein-4B --apply   # back to Klein

It turns the named editor's row on and the other's off in one transaction, and refuses
an editor without a row or without a price. The API reads the rows on every request, so
it takes effect at once.

**Before switching to H3**, in this order. Steps 1 to 3 change nothing for visitors.

1. The site (Angular) with this editor code is deployed, a day or more ahead, so that
   open tabs and the service worker have picked it up. A page loaded before it does not
   recognise H3 as the site's editor and shows no editor until it is reloaded.
2. The API that knows H3 is running (below). The API before it must never see an active
   H3 row: it would list it as an ordinary generation model.
3. Migration [074_minimax_h3_image_editor.sql](migrations/074_minimax_h3_image_editor.sql)
   is applied. It adds H3's row switched off at 40 credits and never switches the site,
   also when it is run again.
4. A worker that takes visitors' jobs serves `MiniMax-H3-Image`. The development worker
   `h3dev` reads the test queue only and does not count.

Klein stays installed on the workers that serve it today, so going back is the same
command with Klein's name. A visitor with the editor open at the moment of a switch gets
the refusal above once and reloads. Jobs already queued for the old editor are still
served by its workers.

**The API release.** The running API is not this working tree: it has the child prompt
block, the LoRA content policy and the two Krea checkpoints, which this tree lacks, and
this tree has other work in progress. Never build the API image from this folder. The
image is the running image plus three files, in `D:\mfb_wt\h3_switch\deploy\image`:
`backend.py` (the running one with `deploy\backend.patch` applied), and this tree's
`image_edit.py` and `helper_functions.py`. It is built as
`mobians-api:h3-editor-on-krea-two-20261204` and is not running.
`python D:\mfb_wt\h3_switch\deploy\swap_backend.py` swaps the container and keeps the
old one as `mobians_api_before_h3_editor_20261204`; `--rollback` puts it back. After a
later change to those files here, make the merged `backend.py` again with
`D:\mfb_wt\h3_switch\port_backend.py` and rebuild.

The development settings below still work before the switch. Once a model is the site's
editor they do nothing for it.

## Evaluation editors (development only)

A second editor can be tried on the development site without touching production.
`image_edit.EDITORS` lists the candidates (today `MiniMax-H3-Image`, 6 steps,
and `P-H3-Image`, 8 steps; both at twice Klein's working size on each side). One exists
only on a backend whose environment names it in `IMAGE_EDIT_EVALUATION_MODELS` (model ids
separated by commas). Set it in the terminal that starts the development backend:

    $env:IMAGE_EDIT_EVALUATION_MODELS = 'MiniMax-H3-Image,P-H3-Image'; python -m uvicorn backend:app --reload --host 0.0.0.0 --port 8001

The "Python: FastAPI" launch in this folder's `.vscode/launch.json` sets it too, but that
file only applies when VS Code is opened on this folder, not from the repository's
workspace. Never put it in `.env`: the live container is started from that file.

With the switch on, `/models` lists the editor for signed-in accounts (`editor_only`,
`evaluation_only`, 0 credits, no database row), the editor shows an "Editing model"
choice, and that editor's jobs are always free and always `is_dev_job=true`, so only a
worker started with `--job-env test` that serves the model picks them up. Without the
switch the model is refused like a retired one. Klein's rules are the same either way.

Both candidates list `supports_prompt_enhancer`. The site then offers a "Prompt
Enhancement" checkbox, and a job sent with `enhance_prompt: true` carries that flag in its
`edit_input`, where the worker's editor child reads it: a language model that sees the
pictures rewrites the instruction before the edit. No table or column changed. For Klein
and any editor without an enhancer the flag is dropped.

### What an editor can do: pictures and result shapes

Each editor's catalog entry says what the site may offer for it, so nothing about a
model is written into the site's code:

- `max_reference_images`: pictures per edit, the first one included. 3 for Klein and
  `P-H3-Image` (one picture and up to two references), 4 for `MiniMax-H3-Image`.
- `numbered_pictures`: the editor shows one numbered set ("Image 1", "More pictures")
  instead of "Image to edit" and "References".
- `reference_short_edge`: the editor shrinks pictures 2 and up to this short edge before
  sending (1024 for `MiniMax-H3-Image`; its worker does the same).
- `output_shapes`: the result shapes a visitor may choose besides "Same as image 1".
  Empty for Klein and `P-H3-Image`. For `MiniMax-H3-Image`: 1:1, 2:3, 3:2, 3:4, 4:3, 9:16,
  16:9 and 21:9, each about the area of an ordinary edit of that model (`shape_size`).

A job chooses a shape with `output_shape`. `validate_request` accepts it only for an
editor that lists it (400 otherwise), refuses it together with a painted selection (the
worker pastes a selection back onto image 1, which needs image 1's shape), and sets the
job's width and height from it. The choice goes to the worker inside `edit_input` and is
left out of the provenance saved with the picture: the result's own size records it, and
history sync and character looks check that record with `extra='forbid'`. The pictures of
one request may be 24 MB together. Klein's limits and messages are unchanged.

### Extending image 1 (`supports_extend`)

An editor whose catalog entry says `supports_extend` (`MiniMax-H3-Image`) can widen image 1
to a chosen shape without touching it. The site offers "Extend image 1" under "Result
shape" and sends `extend_image: true` with the shape and no instruction. `validate_request`
accepts it only with a listed shape that is wider than image 1 by at least
`EXTEND_MIN_WIDENING` (1.05; the site uses the same factor) and with image 1 alone (no
further pictures; a painted selection is already excluded by the shape). It writes the
job's instruction itself (`EXTEND_INSTRUCTION`) and puts `extend: true` into `edit_input`
for the worker, which holds image 1 in place while the model fills the new space on both
sides and then puts image 1's own pixels over its place (worker:
`mobians_generator/gpu1_39/h3_image_extend.py`). Like the shape, the flag is left out of
the saved provenance. For any other editor the field is dropped and the request is an
ordinary edit. Making a picture taller is not offered: measured, the model repeats the
subject above and below.

### Editing from the picture without the site's mark (`unmarked_sources`)

A picture the site handed out carries the "Mobians.ai" mark, and an editing model copies
or moves it. For an editor flagged `unmarked_sources` in `image_edit.EDITORS` (the two H3
editors; Klein is unchanged) `backend.use_unmarked_edit_pictures` replaces image 1 and
every further picture by its stored copy without the mark, the way
`replace_request_image_with_original_by_hash` does for img2img:

- the picture's perceptual hash is looked up in `image_edit_hashes` (edit results; up to 4
  bits off) and in `hashes` (generated pictures; exact, as `get_image_by_hash` does), and
  the pixels are read from that job's row in `generation_queue`;
- a stored picture is used only if it is the upload as the site hands it out
  (`image_edit.picture_difference`: the two compared in 16x16 blocks of 256x256 copies,
  with and without the mark). A matching hash alone is not enough: an edit and the picture
  it was made from can share one, and the edit must not be undone. Measured on the site's
  own pictures, a handed-out copy differs from its stored picture by 0 to 3.4 of 255 and
  an edit from its source by 10 or more; the limit is 6;
- the stored copy comes back at the upload's size, so the working size and a painted
  selection stay valid. Anything that fails leaves the request as it was sent.

A stored copy exists only as long as `generation_queue` keeps the job, about two days.
For a picture without one, the mark is computed away instead (`image_edit.without_mark`):
the mark is laid on half-transparent, at a place and size that follow from the picture's
size, so the picture underneath is `(seen - mark * alpha) / (1 - alpha)`, with the mark's
own layer from `helper_functions._watermark_layer` (the same function that draws it).

- The mark counts as present when the picture is about 127 brighter over the mark's white
  letters than over their black outline (`mark_signal`; measured 120 to 131 with the mark,
  -8 to 5 without, limit 112). A picture that was edited and stamped again carries the mark
  twice (signal about 190) and is taken through the arithmetic twice.
- What is left must show no mark (signal under 12.5). Where a model redrew the mark itself,
  or the picture was shrunk or cropped after it was handed out, the arithmetic would leave
  traces, and the picture is used as sent.
- On a lossless file the picture comes back within 1 or 2 of 255; on a lossy one (WebP,
  JPEG) a faint grain can remain where the letters were.

Of the 150 most recent edits on 2026-12-05, image 1 came from its stored copy in 56, had its
mark computed away in 8, carried no mark in 85, and kept a mark in 1. The lookup takes 0.1 s
at the median, the arithmetic 0.03 s.

### Trying a candidate as Klein's replacement

To see the site as it would be after a switch, name one listed candidate in
`IMAGE_EDIT_REPLACEMENT_PREVIEW` as well:

    $env:IMAGE_EDIT_EVALUATION_MODELS = 'MiniMax-H3-Image'; $env:IMAGE_EDIT_REPLACEMENT_PREVIEW = 'MiniMax-H3-Image'; python -m uvicorn backend:app --reload --host 0.0.0.0 --port 8001

Its catalog entry then carries `replaces_site_editor` and `prompt_enhancer_default`: the
editor offers that model alone (no "Editing model" choice, Klein hidden) and "Prompt
Enhancement" starts ticked; a visitor can untick it, and the choice lasts until the
page is reloaded. The editor presents it as the site's editor, not as a test model: no
test-model note, and the Priority queue is offered at the price the editor is to have
after the switch: its `priority_price` in `image_edit.EDITORS` (40 credits for
`MiniMax-H3-Image`, the owner's decision of 2026-12-04: Krea 2's price, for about the same
time on a card), or Klein's price for an editor without one. That catalog entry displays
it as its `credit_cost`. Only the presentation changes: the job's own price
lookup (`/credits/cost/<model>`, `submit_job`) still finds 0, a job sent on the Priority
queue is queued free and charged nothing, every job is `is_dev_job=true`, Klein stays in
the catalog and still works for anything that asks for it, and an API client that does
not send `enhance_prompt` gets no rewrite. Like the other switch, never
in `.env`. Which language model does the rewriting is the worker's setting
(`MOBIANS_H3_ENHANCER` in its profile).

The worker side, the evaluation and how to run it: `D:\mfb_wt\h3_image\REPORT.md`.

## Validation evidence

Model-cache integration and allocator validation:
`../artifacts/api-outage-20260927/model-cache-smoke/`.
Original release artifacts: `../artifacts/klein_production/`.
They include test/build logs, the catalog before/after snapshot and final flow
validation. The 20-case model comparison is in
`../artifacts/furry_edit_comparison/report.html`; it measured a warm 4B median
of 8.86 seconds on the 5090, excluding queue waiting. Production latency can
increase with model transfers and concurrent site load.
