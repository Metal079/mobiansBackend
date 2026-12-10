# MiniMax H3 video generation

Video generation has three moving parts:

1. The existing FastAPI backend authenticates users, enforces the three-job limit, charges/refunds credits, exposes job state, and proxies authorized media Range requests.
2. PostgreSQL stores queue state, retained thumbnails, service state, and credit transactions.
3. One `video_worker.py` process runs beside ComfyUI and owns submission, progress, output metadata, reconciliation, storage checks, and file cleanup.

The worker is intentionally not started inside `backend.py`. Production runs four Uvicorn workers, and embedding the queue loop there would create four competing long-lived Comfy clients. A database advisory lock still prevents two dedicated video workers from running accidentally.

## Rollout order

Keep `VIDEO_GENERATION_ENABLED=0` until every step succeeds:

1. Apply `migrations/033_create_video_generation.sql`, followed by `migrations/035_add_video_output_options.sql` and `migrations/036_expand_video_duration_to_15_seconds.sql`, to the backend PostgreSQL database.
2. Install the current backend requirements with the same Python executable used to launch the worker: `python -m pip install -r requirements.txt`.
3. Configure the worker and backend environment variables below.
4. On the PC that will run the worker, run `python video_worker.py --health-check`.
5. Start `python video_worker.py`. The service begins in `maintenance` by default.
6. In Admin → Video Service, confirm a fresh heartbeat, expected disk values, and no missing-node/model/converter message.
7. For an isolated smoke test, set both the non-public test backend and worker to `VIDEO_JOB_ENV=development`. Set `VIDEO_GENERATION_ENABLED=1` on that backend, restart both processes, and change the admin desired state to `available` only when ready to submit.
8. Run one five-second first-frame job and one five-second first/last transition from the test deployment. Development jobs still charge normal credits, so use a funded test account.
9. Confirm 24 fps, 640×640 / 768×512 / 512×768 output as selected, browser playback, Range seeking, audio and silent MP4 outputs, a looping GIF output, and the workflow-snapped duration (about 5.17 seconds for a requested five seconds).
10. Return the service to `maintenance`, set `VIDEO_GENERATION_ENABLED=0`, and restart the test backend after the smoke test.
11. For rollout, set both processes to `VIDEO_JOB_ENV=production`, start the worker, confirm its heartbeat, set the desired state to `available`, then enable `VIDEO_GENERATION_ENABLED=1` and restart the public web backend.

The connected database did not have the video tables when this feature was implemented; the migration was validated against a disposable PostgreSQL 16 instance and was not applied to production automatically.

## Backend environment

```dotenv
VIDEO_GENERATION_ENABLED=0
VIDEO_MEDIA_TOKEN_SECRET=replace-with-a-long-random-secret
VIDEO_HEARTBEAT_TIMEOUT_SECONDS=45
VIDEO_MEDIA_TOKEN_TTL_SECONDS=600
VIDEO_JOB_ENV=production

# From the web backend host, this must reach the ComfyUI PC.
COMFYUI_BASE_URL=http://COMFY_PC_LAN_ADDRESS:8188
```

Use the same `VIDEO_MEDIA_TOKEN_SECRET` for every Uvicorn/Gunicorn backend process. Do not expose ComfyUI directly to public clients; only the authenticated backend media proxy should be public.

## Worker environment

The worker uses `DATABASE_URL` when present. Otherwise it uses the backend's existing `DBHOST`, `DBNAME`, `DBUSER`, and `DBPASS` variables.

```dotenv
DATABASE_URL=postgresql://user:password@backend-db-host/database
COMFYUI_BASE_URL=http://127.0.0.1:8188
COMFYUI_OUTPUT_DIR=D:\ComfyUI\output
COMFYUI_INPUT_DIR=D:\ComfyUI\input
VIDEO_JOB_ENV=production
VIDEO_WORKER_POLL_SECONDS=3
VIDEO_WORKER_HEARTBEAT_SECONDS=5
VIDEO_GENERATION_TIMEOUT_SECONDS=7200
VIDEO_MIN_FREE_BYTES=21474836480
```

`VIDEO_JOB_ENV=development` is available for a separate development deployment. The web backend and worker must use the same value. Public clients cannot choose this flag.

The worker may run on the backend PC when the ComfyUI PC exposes its input and output directories as Windows shares. Prefer UNC paths over mapped drive letters so background tasks retain access, for example:

```dotenv
COMFYUI_BASE_URL=http://192.168.40.237:8188
COMFYUI_OUTPUT_DIR=//OMEN/Comfy-Desktop/ComfyUI-Shared/output
COMFYUI_INPUT_DIR=//OMEN/Comfy-Desktop/ComfyUI-Shared/input
```

The output directory is a strict path sandbox. Put it on SSD/NVMe storage where possible. The worker pauses before claiming another job whenever free space is below the greater of 20 GB or 10% of the volume.

## Reference pricing

### Keeping a reference video's original soundtrack

Apply `migrations/047_video_original_audio.sql` before running the updated
worker. The worker advertises support with `original_audio_heartbeat_at` matching
its current heartbeat. `/video/config` exposes `original_audio_available` only
for a currently available worker that supports this feature. Requests selecting
original audio are rejected before charging when that capability is absent,
including a second check under the service-row lock.

REF2V submissions may set `original_audio_reference` to the zero-based index of
one uploaded video. The source must have an audio track, the output must be MP4,
and sound must be enabled. The API extracts its original AAC soundtrack without
re-encoding; other source codecs convert once to browser-compatible AAC. This
track is stored separately from the normalized model reference. Only the selected
track is enabled as audio conditioning (the active `<Audio 1>` reference), and
audio-direction text is ignored for this output mode.

The worker omits generated audio from the ComfyUI output, applies the existing
video watermark, and then copies the stored soundtrack into the finished MP4.
Video packets are unchanged by the audio-copy step. Audio starts at the beginning
of the result; longer tracks are trimmed at audio packet boundaries, and shorter
tracks leave a silent ending. This preserves the words and voices but does not
guarantee lip sync when generated movement or shot timing differs from the input.

The completed `.original-audio.mp4` is reusable after an interrupted worker run.
Missing source audio fails/refunds the job instead of silently using generated
speech. Stored soundtrack bytes are cleared on completion, cancellation, failure,
or expiry. The selected index remains in the job payload for display. Duration
and reference pricing are unchanged.

In the frontend, choose **Finished video audio → Keep original audio — Video N**.
**Match source length** selects a supported duration covering the source. Removing
the chosen video blocks submission until another source or generated audio is
explicitly selected. GIF and silent output clear the original-audio selection.

`video_pricing.py` owns the `ref2v-04mp-v3` schedule. The five-second FL2V base
is 70 credits. Duration prices are the previous schedule scaled by 70/80 and
rounded upward to ten credits. Prices within five credits of their previous
value would keep that value; none of the reduced duration prices meets that
threshold. Single-image REF2V uses the same duration price:

| Output seconds | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Credits | 70 | 110 | 140 | 160 | 190 | 210 | 240 | 270 | 290 | 320 | 350 |

New generations also support every whole second through 20 seconds:

| Output seconds | 16 | 17 | 18 | 19 | 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Credits | 410 | 420 | 470 | 490 | 520 |

The September 14 benchmark measured every new duration using the production
hybrid model and eight-step Turbo profile. The repeated 15s baseline had a median
of 89.310s execution; the repeated 20s baseline had a median of 131.762s.
New base prices preserve the 15s/350-credit anchor, scale by measured execution
time, and round upward to ten credits. Existing 5–15s prices are unchanged.
The unequal frame increments on H3's 17k+5 grid account for unequal price steps.
A nominal 20s generation contains 481 frames at 24 fps (20.042s).

For 16–20s reference generation, reference surcharges interpolate by output
frame count from the existing 15s schedule to the measured 20s overhead. Image
counts retain the earlier calibration shape; multiple-video and mixed-input
combinations remain estimates. See `artifacts/minimax_h3_20s/REPORT.md` for
measurements, quality notes, and validation evidence. Reference input clips now
support 20s, with a 0.05s upper-bound tolerance to preserve generated 481-frame
clips (20.042s). The config advertises this tolerance separately from the nominal
20s limit. Extensions continue to offer 5–15s additions.

Reference preprocessing preserves the full accepted clip, including its ending
and optional audio. The model uses at most the requested output frame count and
rounds usable references down to its 17k+5 frame grid. Pricing clips each of the
15s and 20s calibration endpoints independently. Reference workloads beyond the
measured 345-frame input extrapolate the existing marginal cost curve; the
original 0.25–15s input quotes remain unchanged.

Apply `migrations/046_expand_video_duration_to_20_seconds.sql` in one transaction
before activating the updated API and worker. Restart the worker while idle so
it loads the expanded duration schedule; update the API and frontend together.
The migration preserves the 15s extension-addition constraint. The frontend
length slider takes its options and prices from `/video/config` and debounces
reference quotes by 250ms while immediately invalidating the previous price.

New reference videos are capped at
~0.4 MP before storage and generation; upload resolution and reference audio do
not add surcharges. Image count, total usable reference video frames, and output
length determine the reference surcharge. Long uploads include the measured
extra decoding overhead beyond their usable opening segment.

Five-second examples (full video references here are the benchmark's 124 frames,
about 5.17 seconds):

| References | Credits |
| --- | ---: |
| 1 image | 70 |
| 3 images | 100 |
| 6 images | 110 |
| 9 images | 120 |
| 1 one-second video | 90 |
| 1 full video reference | 200 |
| 2 full video references | 340 |
| 3 full video references | 530 |
| 3 images + 1 full video reference | 210 |

At ten seconds: 9 images cost 280, a 5.17-second reference costs 390, and a
15-second upload costs 630 (only 10.125 seconds of its video are usable).
An exact 5.0-second reference can cost less than a 5.17-second reference because
MiniMax rounds reference frames down to its 17k+5 grid. The UI shows the quote
for the selected files rather than assuming a flat fee per file.

Calibration uses the September 7 benchmark medians: FL2V execution 25.298 seconds
at five-second output, 58.514 seconds at ten-second output. Reference overhead is
interpolated between measured image counts and total video frame counts. Mixed
inputs add the measured per-image overhead from the three-images-plus-video
case. Output lengths between five and ten seconds interpolate execution costs;
11-15 seconds retain that extrapolated trend; 16–20s use the additional measured
20s calibration described above. Unmeasured combinations are estimates to
calibrate with future production data. Reference surcharges scale from the
reduced FL2V price at each output length; totals round upward to the next ten.
See `artifacts/minimax_h3_ref_pricing/REPORT.md` for the original measurements.

`POST /video/quote` takes form fields `generation_mode`, `duration_seconds`,
`reference_image_count`, and `reference_video_seconds` (a JSON array). It returns
`pricing_version`, `credit_cost`, `base_cost`, `reference_cost`, and
`effective_video_seconds`. This public, calculation-only endpoint stores no media
and does not debit credits. The frontend cancels stale requests and blocks REF2V
submission until the current selection has a quote; failed requests have a retry.

`POST /video/jobs` requires `expected_credit_cost` and `pricing_version` for REF2V.
The backend recomputes the price from the actual uploaded image count and decoded
video durations. Missing/stale quotes or mismatches return HTTP 409 with
`detail.code=video_price_changed` and the checked quote before any job/debit is
written. The website displays that quote for review and requires another Generate
click; it never silently charges a higher price. FL2V retains compatibility with
older clients that omit quote fields. Existing REF2V tabs must refresh to quote.

The accepted cost is persisted in the existing `credit_cost` field. Cancellation
and failure refund that original amount once, even if pricing later changes.
The original reference-pricing change did not require a database migration or
worker restart. The 20s duration expansion does require migration 046 and a
worker restart as described above. Refunds continue using the job's stored cost.

## Hybrid FL2V / REF2V workflow contract

Apply `migrations/042_video_reference_inputs.sql` before starting this backend/worker version.
It adds the job mode and reference counts, plus ordered `video_generation_references`
rows. Existing jobs default to `fl2v`. The same API endpoint and queue serve both modes.

The template is `video_workflows/minimax_h3_hybrid_api.json`. The builder directly
selects the requested conditioning branch and prunes every inactive dependency
and example media loader before submitting to ComfyUI. Runtime switch nodes are
not required by website jobs.

Shared generation settings: hybrid FL2V/REF2V model, Turbo v4 LoRA at strength 1,
using `minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors`,
Euler with the Beta scheduler, eight steps, the supplied sigma shifts and attention backend, 24 fps, and
0.4 megapixels. Existing square/landscape/portrait controls and duration pricing
remain server-authoritative.

Per-job mapping:

- FL2V: node `164` conditions on first image `162` and optional ending image `163`.
- REF2V: node `136` receives up to nine images and three videos; the builder creates
  only the needed loaders and pairs audio with its corresponding reference video.
- Visual/audio prompt: selected conditioning node. Audio direction is omitted
  for silent outputs.
- Duration `132`, seed `129`, output prefix `92`. Output width/height are set directly on the selected conditioning node to exactly 640x640, 768x512, or 512x768; the unused resolution selector is pruned to avoid rounding drift.
- Silent output removes the audio connection from `130`. A selected reference
  soundtrack may still condition a silent output.

`POST /video/jobs` accepts `generation_mode=fl2v|ref2v` (default `fl2v`). FL2V uses
`first_frame`, optional `last_frame`, and their existing provenance fields. REF2V
uses repeated `reference_images` / `reference_videos` upload parts, plus JSON
arrays `reference_image_sources` (`upload` or `history`, in image order) and
`reference_video_audio` (booleans, in video order). Input modes cannot be mixed.
At least one reference is required in REF2V. The config endpoint advertises all
limits and supported modes.

Images: JPEG/PNG/WebP, up to 15 MB each. Videos: MP4/MOV/WebM, 0.25–20 seconds
(plus the 0.05s generated-frame tolerance),
up to 50 MB each, at most 4K. All uploaded reference files must total at most
150 MB. The API validates and converts video references to 24 fps MP4 with a
maximum area of 409,600 pixels (~0.4 MP) and maximum 1280-pixel side, preserving
aspect ratio. Bounds account for MiniMax's 32-pixel canvas rounding, so neither
reference encoding nor sampling receives a higher-resolution reference canvas.
Smaller references are not enlarged by normalization. Audio is retained only
when selected and present. This happens before references are stored or sent to
ComfyUI; previously queued uploads retain their original normalized media.
Generated output dimensions continue to use the independent 0.4 MP presets.
Ensure the reverse proxy's request limit allows the intended multipart size.

Direct image uploads receive the existing Mobians watermark; history images
retain their existing provenance behavior. References keep their per-kind order.
Raw reference bytes are released after ComfyUI accepts a job, or on cancellation
or failure. Input filenames remain for expiry cleanup. The first available
reference supplies the queue preview, including video-only reference jobs.

GIF generation still uses the worker's bundled FFmpeg conversion. Workers must
be restarted to load the updated code and workflow. Confirm no job is processing
before stopping the old process; check the new worker using:

```powershell
python video_worker.py --health-check
```

## Video extensions

Apply `migrations/043_video_extensions.sql` before running this API/worker version.
The migration extends the shared queue and adds a separate extension-input table.
Restart the worker after updating its code, when no job is processing. Its health
check must find `MiniMaxH3AddGuide`. `/video/config` advertises
`extension.enabled=true` only while the current worker heartbeat also confirms
extension support; an older worker cannot accidentally enable submissions.

`POST /video/extensions/quote` accepts a multipart `duration_seconds` from 5 to
15 and returns the authoritative fee, pricing version, frame count, and actual
added duration. Launch prices are flat for originals up to 60 seconds, with audio
included:

| Approximate seconds added | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Credits | 110 | 140 | 190 | 220 | 250 | 270 | 300 | 330 | 330 | 380 | 420 |

Pricing version: `extend-04mp-v1`. Existing FL2V and REF2V prices are independent
of these fees and retain the 70-credit FL2V baseline.

`POST /video/extensions` requires authentication and multipart fields:

- `request_id`: client-generated UUID, reused when retrying the same submission.
- Exactly one of `source_job_id` (owned, completed, unexpired MP4) or `source_video`
  (MP4/MOV/WebM upload, at most 50 MB and 60 seconds).
- `prompt`, `duration_seconds`, `continue_audio` (default true), optional
  `audio_prompt` and `seed`.
- `expected_credit_cost` and `pricing_version` from the reviewed quote. A stale
  price returns 409 with the new quote before charging.

The same user/request UUID returns the existing booking without another debit;
changing its source or generation settings returns 409. Store the UUID until the
outcome is known. Admission, the three-active-job limit, source ownership,
available credits, debit, job, and extension metadata are checked/committed in
one transaction. Queued cancellation and generation failure use the existing
exactly-once refund path. Active child jobs pin their originals against expiry
cleanup until they finish or terminate.

Uploads are decoded and normalized to 24 fps and a bounded ~0.4 MP canvas before
booking. Small originals are not enlarged. Unusual aspect ratios are padded to
the model's 32-pixel grid during inference and cropped for the result. Compatible
Mobians outputs are reused for the source snapshot. At least 39 source frames
(1.625 seconds) are required; static GIFs and originals longer than 60 seconds are
rejected. A result longer than 60 seconds remains playable/downloadable but
cannot be extended again until the user supplies a shorter original.

The worker takes the last 39 video/audio frames (1.625 seconds, shown as 1.6 seconds) as native guide context and
generates context plus a new block of frames, using the production hybrid model,
Turbo LoRA, and eight-step settings. New frames use the model's 17-frame grid, so
the selected duration is approximate: +5 seconds adds 119 frames (4.958 seconds),
and +10 adds 238 frames (9.917 seconds). The result contains all
original footage and the new suffix. Audio uses a 20 ms blend from generated
overlap without shortening the output; checking Disable sound removes the audio
track from the entire combined result. Exact dialogue wording
remains model-dependent.

`output_frame_count`, `output_duration_seconds`, `source_duration_seconds`,
`added_duration_seconds`, and `output_has_audio` describe the delivered result.
The shared media/token, download, polling, and 24-hour retention routes serve
extensions as normal jobs. Worker input snapshots and intermediate outputs use
job-specific directories. Snapshots survive a restart until completion; final
files are atomically published and validated before the job completes. Recovery
checks ComfyUI queue/history using the stored client/job identifiers, avoiding a
second submission after a lost acknowledgement. An unrecoverable job is refunded.

The optional `tests/serve_video_extension_preview.py` harness runs real routes
and GPU jobs against connection-local temporary SQL tables and a fixed QA user.
It is for local validation only and must never be deployed as the backend.

## Validation

```powershell
$env:MOBIANS_VIDEO_TEST_DB = "1"
python -m unittest discover -s tests -p "test_video_*.py"
```

The opt-in database tests use only connection-local temporary tables/functions;
they test real multipart routes, media decoding, charging/refunds, ownership,
worker routing and file cleanup. They do not submit GPU jobs. The optional local
`tests/serve_video_preview.py` harness is for isolated QA only and must never be
deployed as the production backend.

## Operations

- `available`: accepts new jobs and processes the queue.
- `draining`: blocks submissions immediately, finishes pending/processing jobs, then changes to `maintenance`.
- `maintenance`: does not claim work. Retained completed files remain playable while ComfyUI is reachable.
- stale heartbeat: the backend computes `offline`, blocks before charging, and returns `503` for temporarily unavailable media.
- expired media: returns `410`; cleanup runs at worker startup and every ten minutes.

If ComfyUI disappears during processing, that job stays in PostgreSQL. After recovery, the worker checks Comfy history and queue state. It completes a recoverable output or fails and refunds an unrecoverable job; other pending jobs remain intact.

## Finished reference-video watermark

Ref2V outputs have the existing translucent, outlined `Mobians.ai` watermark
burned into every frame after generation, before GIF conversion and completion.
Watermarking reference images alone cannot guarantee that the model reproduces
the branding. The final encode retains the original dimensions, frame rate, and
audio stream. It runs outside the worker event loop and uses an atomic output
rename; interrupted jobs reuse the finished watermarked MP4 or GIF. Restart the
video worker to apply this change to future completions. Already completed videos
are not retroactively modified.

## Motion quality correction

The original supplied hybrid JSON selected the raw Larry v4 LoRA through
ComfyUI's standard loader. On the installed ComfyUI, all 518 tensors were
skipped; a matching on/off test produced identical decoded frames. Combined
with only four base-model steps, this caused pronounced motion trails.

Use the pruned ComfyUI compatibility checkpoint named above with the standard
`LoraLoaderModelOnly`. The verified copy is SHA-256
`7098acf3ee75028fd9fcd948f50fcc8d995057fabb76f86bd3ca2c0ffc58e409` from
https://huggingface.co/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI.
It loads 208 adapters without skipped tensors on the configured hybrid model.
This compatibility conversion omits the pruned model's incompatible AdaLN
adapters; using the raw full checkpoint instead requires the author's custom
loader and is not interchangeable with this standard-loader configuration.
Eight steps with Euler/Beta were tested at the existing ~0.4 MP presets.
See `artifacts/minimax_h3_quality/` for matched clips, workflows and logs.


## Extensions with optional image references

Apply `migrations/044_video_extension_references.sql` before restarting the worker.
New bookings use 39 frames of context. Existing 22-frame bookings still recover
with their stored frame plan. Availability requires a matching
`extension_v2_heartbeat_at` so an older worker cannot accept the new inputs.

The extension composer accepts up to eight optional JPEG/PNG/WebP images, using
the existing 15 MB per-image validation and temporary job-reference storage.
References are selected for this request; there is no saved-reference library,
automatic inheritance from the original job, or first/last-frame picker.
When images are supplied, the worker uses native `MiniMaxH3ReferenceToVideo` plus
`MiniMaxH3AddGuide` with a fresh unmasked target. The current video's ending frame
occupies one reference slot after the user images to anchor the scene;
it is added after all user images, so their `<Picture N>` tags remain stable.
Without images, the existing FL2V conditioning plus AddGuide path remains in use.
No feathered denoise masks or third-party nodes are required.

Base extension prices remain unchanged. The first user image is included. For
additional images, add the existing Ref2V image-only `reference_cost` for the
selected added duration to the extension base price. The internal scene image
has no separate charge. Pricing version: `extend-04mp-v2`. Quotes return
`base_cost`, `reference_cost`, and `reference_image_count`; submission prices are
recomputed from the actual uploaded image count. Ordered image hashes form part
of the idempotency fingerprint. Uploads follow the existing image normalization
and watermark policy. Normalized references are capped at 150 MB total.

`Disable sound` is unchecked by default, matching FL2V and Ref2V. Checking it
removes all audio from the original and added footage in the delivered result. Audio
direction remains visible but disabled, and the draft is preserved when toggling.


## Animated GIF extension sources

Extensions accept uploaded GIF87a/GIF89a animations and completed GIF jobs from
My videos. Originals still have a 60-second/50 MB upload limit and must contain
at least 1.625 seconds. Only one playback of a looping GIF becomes the original
footage. Frame delays are preserved while normalizing to 24 fps; generated 12 fps
GIFs follow the same path. Static GIFs are rejected. Extensions return one combined
MP4 or looping GIF according to Send as GIF. MP4 can include audio when Disable
sound is unchecked. GIF input has no audio to preserve.

The authenticated `/video/extensions/gif-preview` route accepts either
`source_video` or `source_job_id` and returns a private, non-cacheable MP4 preview.
Saved GIFs require ownership, completion, and non-expiration before fetching the
file from the fixed ComfyUI storage endpoint. Reads are bounded to 50 MB with a
60-second storage timeout; normalization shares the existing two-slot limit.
Previews are temporary, create no jobs, and charge no credits. The browser uses
the preview for seeking and duration display, releases its object URL when the
source changes, and submits the original GIF file or owned job ID for booking.
The existing source pin and worker snapshot keep saved GIFs available until the
extension completes. No schema or pricing change is required for GIF inputs.

## Extension output options

Apply migration `045_video_extension_output_options.sql` and restart the idle
worker to enable whole-result muting and GIF export. Availability checks the new
`extension_output_heartbeat_at` against the current worker heartbeat, preventing
an older worker from accepting unsupported output settings.

`POST /video/extensions` accepts `output_format` (`video` or `gif`, default video)
and `disable_sound`. The older `continue_audio` parameter remains a fallback when
`disable_sound` is absent. GIF always forces sound off and discards audio direction
server-side. Format participates in the retry fingerprint. Base and reference
prices are unchanged, and the first reference image remains included.

The worker joins the original and generated suffix before converting the complete
result with the same 12 fps palette-based GIF encoder used by FL2V and Ref2V.
Completed GIFs are verified for resolution and full duration. Their queue frame
count describes the 24 fps equivalent timeline, calculated from actual GIF frame
delays, so duration displays and future extensions remain correct. Recovery reuses
a completed MP4 or GIF and does not regenerate an accepted job. Muted MP4 outputs
have no audio stream; the user's source file is retained unchanged.

## Original soundtrack guidance during generation

Apply `048_video_audio_guidance.sql` before updating the API and worker. Restart
the worker when idle. The original-audio option requires the current worker's
`original_audio_guidance_heartbeat_at` and capability version 1; older workers
cannot advertise the new behavior. Existing queued legacy jobs retain their
original output-only soundtrack behavior.

New Ref2V jobs selecting `original_audio_reference` use the combined method:
the selected soundtrack remains paired reference conditioning and is also VAE
encoded into the target audio stream with a zero noise mask. Native
`LTXVConcatAVLatent` supports H3 and keeps the video stream denoisable. The worker
prepares stereo 32 kHz PCM to the entire target audio grid **before** encoding,
so a short recording cannot leave an unlocked generated-audio tail. No custom
nodes or additional models are needed. The final source soundtrack copy remains
for audio fidelity after the video has been generated against the protected audio.

`match_original_audio_length=true` is allowed only with original audio. The API
derives the output grid from validated source duration, selects the cheapest
existing Ref2V duration tier covering it, and stores `output_frame_count`. After
migration 049, the minimum is 73 frames; the maximum is 481. The 5.81s example produces 141
frames (5.875s) in the 6-second tier. Audio uses round(frames * 40 / 24) steps,
800 PCM samples per step. Input videos up to 20.05s retain the existing tolerance.
Changing the UI duration slider exits source-length matching.

The quote API accepts optional `original_audio_reference` in
`POST /video/quote`. The quote includes the selected reference's upward frame-grid
padding. The reference is padded only to its own next grid boundary and clipped
to the output; it is never stretched to a longer output. Normal-mode prices are
unchanged, and audio locking has no separate surcharge. The existing stale-quote
check recomputes costs from decoded uploads before any charge.

Prepared WAV/video files live under `video_audio_guidance/<job UUID>` in Comfy
input storage. Source bytes remain in the queue until success or failure so
pre-submission interruptions can be retried. Accepted prompts use normal history
recovery. Completion verifies the expected frame count, preserves the final
soundtrack, clears retained audio bytes, and cleans the guidance directory.
Failed/cancelled jobs use existing refund and expiry cleanup paths.

Validation and generated examples: `../artifacts/website_audio_guidance`.

## Three-second Ref2V minimum

Migration `049_ref2v_three_second_minimum.sql` enables 3–20s Ref2V requests.
Image animation retains 5–20s, and extension additions retain 5–15s. The worker
must be restarted with the new code; `ref2v_short_heartbeat_at` advertises support
and prevents the API accepting short jobs while an older worker is active.

`GET /video/config` exposes separate `ref2v_durations` and `ref2v_prices` fields;
the existing `durations` and `prices` remain the image-animation schedule.
Switching from a short Ref2V selection to image animation raises the selection
to that mode's minimum. Config refresh preserves valid short selections.

Pricing version `ref2v-04mp-v5` sets 3s/4s base prices to 50/60 credits. All 5–20s
prices are unchanged. Short reference surcharges use the 5s calibration at the
actual usable reference frame count, avoiding backward extrapolation of the
5–10s runtime model. Reference costs are added to the base as before.

At 24 fps, nominal 3s produces 73 frames (3.042s); nominal 4s produces 107 frames
(4.458s). Matching a 3.13s source selects 90 frames (3.75s), priced in the 4s tier.
This covers the source without truncating it. The matching helper now says
"Closest supported length" to distinguish frame-grid rounding from exact matching.

Real one-image benchmarks: 3s = 15.897s execution; 4s = 22.356s; 5s = 26.325s.
The provided 3.13s source also completed through the UI/API/worker path at 90
frames with its original soundtrack preserved. See `../artifacts/ref2v_three_seconds/REPORT.md`.
