# Image editing

The current implementation uses production Klein 4B. See
[IMAGE_EDITING_PRODUCTION.md](IMAGE_EDITING_PRODUCTION.md) for access, pricing,
the dedicated editor entry point, deployment and rollback.

## Historical evaluation notes (superseded)

The notes below describe earlier private evaluations, not the active configuration.

The shared editor supports text-to-image and instruction editing from generated
images, uploads, image history, and the selected saved character look. Each job
produces one PNG. Editing accepts the main image plus two ordered references.
Painted selections composite the generated result onto the resized source, so
unpainted pixels are preserved at working resolution. Klein does not consume the
mask as a native inpainting control.

Characters stay open while editing. Saving creates a new look and leaves the
original and default selection intact. The save dialog starts with the source
look's appearance prompt and generation recipe. The editing instruction, model,
seed, dimensions, reference IDs, and parent/root lineage are stored separately as
`edit_provenance`. Source pixels can be edited even if their model is unavailable.
An unavailable model in the save recipe must be reviewed or cleared using the
existing model controls before saving.

## Setup

Apply migrations `050_image_editing.sql`, `051_shared_image_editing.sql`, and
`052_klein_priority_pricing.sql`, `053_klein9b_priority_pricing.sql`, and
`054_qwen21_evaluation_pricing.sql` to the API database. All are idempotent;
051 accommodates earlier Qwen metadata.

In `D:\mobians_api`:

```powershell
.\venv_39\Scripts\python.exe scripts\create_image_edit_env.py
.\venv_image_edit\Scripts\python.exe scripts\setup_qwen21.py
```

The separate `venv_image_edit` environment pins Diffusers to commit
`e0abab83b5df05de9e7abd788643c1a7c1e42e28` (0.41.0.dev0), with Transformers
5.17.0. It reuses the installed CUDA Torch dependencies through an overlay; it
does not replace the SDXL/Anima worker environment. The worker starts a child
process with this environment after offloading its resident models. It reuses
that process and its CPU model weights for subsequent editing requests, while
waiting for each request to finish before processing any other job. GPU model
weights are offloaded after every request; a small CUDA workspace/context remains.
This uses approximately 16 GB of additional system RAM to avoid repeated model
loading. Requests stay serialized by the existing worker. Failed, crashed, or
timed-out children are discarded and recreated for the next request. The child
exits on parent pipe closure and belongs to the startup supervisor's Windows job.

The downloader pins official weights to revision
`e7b7dc27f91deacad38e78976d1f2b499d76a294` and checks all downloaded Safetensors
against the repository SHA-256 hashes. Those Klein weights remain available for rollback.
The active Qwen test uses ConvRot INT8 weights, described below.

The API hides the model and rejects requests unless both an enable flag and
tester allowlist are configured:

```text
IMAGE_EDIT_EVAL_ENABLED=true
IMAGE_EDIT_EVAL_USER_IDS=<comma-separated account UUIDs>
```

Alternatively create ignored `image_edit_evaluation.json` alongside `backend.py`:
`{"enabled":true,"user_ids":["<account UUID>"],"models":["Qwen-Image-2.1"]}`. Environment variables override
that file. Keep the file out of images and source control. Preview jobs are
marked as development jobs and processed only by workers using `--job-env test`
or `--job-env all`. Result/status/cancel endpoints require the preview owner.

The free queue costs zero. Priority has a **20-credit placeholder per output**,
for both text generation and editing, including references/masks. Its price is
stored in `generation_models.credit_cost` for the active editing model, with the row kept
inactive because preview access is independently gated. The catalog, price API,
and submission use that same value. The editor shows the charge before submission
and sends a price quote; a changed/missing quote is rejected before credits are
deducted. The existing atomic deduction, pending-job cancellation refund, and
failed-job refund paths apply. Client balance displays refresh after refunds.

The adapter is registered only for PyTorch `cuda:1`, verified on this machine as
the RTX 5090. NVIDIA command-line GPU indices differ from PyTorch here. Use 40
steps for Qwen (four for Klein), guidance 1, approximately one megapixel, with explicit dimensions rounded
to multiples of 32. LoRAs, negative prompts, hires, regional prompting, and denoise
strength are not preview controls.

## Worker startup controls

The automatic worker is Task Scheduler `\Mobians\gpu1`, configured in
`D:\mobians_api\scripts\windows-startup\services.json`. Its supervisor restarts
Python, so killing only Python does not stop it. In an elevated PowerShell:

```powershell
Disable-ScheduledTask -TaskPath '\Mobians\' -TaskName gpu1
# Let the current job finish before stopping the running supervisor/worker.
Stop-ScheduledTask -TaskPath '\Mobians\' -TaskName gpu1
```

To restore it:

```powershell
Enable-ScheduledTask -TaskPath '\Mobians\' -TaskName gpu1
Start-ScheduledTask -TaskPath '\Mobians\' -TaskName gpu1
```

Disabling prevents future starts; it does not stop an already running task.
Stopping the task is not a drain command. Never start a second inference process
on the same GPU while this task's worker is running. Logs are under
`D:\mobians_api\scripts\windows-startup\logs\gpu1`.

## Klein 9B personal comparison

The editor supports both distilled Klein 4B and 9B, using native BF16 weights,
four steps, CFG 1, and one output. Neither is ConvRot INT8. Both priority prices
are 20 credits (migrations 052 and 053); the free queue remains available.
The 9B option stays behind the same server-side tester allowlist.

Authenticate locally with `venv_image_edit/Scripts/hf.exe auth login`, accept
access to the official BFL 9B repository, and run `scripts/setup_klein9b.py` in
the worker environment. This downloads revision
`92196c8e11f7b6cf2b7493e037d8c5345c559216` and verifies every required safetensors
file before writing its readiness manifest. No tokens are stored in this repo.

Enable the 9B entry in `generator_model_config.py`, drain and restart GPU1, and
only then set `"models": ["FLUX.2-klein-9B"]` in the ignored
backend `image_edit_evaluation.json`. The editor uses the server-configured
model without a selector or model badge. It preserves the main generator's
prompt, model, or LoRAs. Provenance always records the model actually submitted.

Both variants share one inference child and one pipeline cache. Changing size
releases the previous CPU pipeline before loading the next; a repeated request
for the same size reuses it. Switching sizes therefore incurs a cold load.
`scripts/smoke_klein9b.py` exercises cold/warm 9B edits and a return to 4B; run
it only while GPU1 is drained and stopped, and restore the worker afterward.

The 9B smoke test on the 5090 measured 68.9 seconds cold and 22.5 seconds warm
for a 768 × 1152 character edit, with 18.3 GiB peak Torch allocation. Switching
back to 4B in that same process succeeded in 27.2 seconds including its reload.
Idle Torch allocation returned to 32 MiB. These measurements exclude queue wait
and vary with concurrent site activity; the saved outputs support personal
quality comparison rather than establishing a general ranking.

9B remains a personal evaluation under its [published license](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/blob/main/LICENSE.md).

## Qwen Image 2.1 private test

The active editor uses native `QwenImage21Pipeline` from the pinned Diffusers
build. `scripts/setup_qwen21.py` pins Comfy-Org weights to
`9a44dbdb47cefd046be9c0a13476192f34c8db8e` and official pipeline configuration to
`790c92633540aa0cb11d9abf19eb46d861714758`. All three checkpoint hashes were verified.

`qwen21_loader.py` streams tensors to avoid Windows whole-file mapping commit
pressure. It preserves INT8 weights and FP32 per-row scales in registered
buffers, validates ConvRot metadata, splits fused gate/up rows together with
scales, maps Qwen3-VL names, and converts the VAE's image-only time axes. Unknown
keys, shapes and quantization schemes are rejected. The 478 quantized linear /
embedding modules use comfy-kitchen 0.2.23; the VAE remains BF16.

Qwen receives the main image and ordered references. For painted edits it also
receives the selection mask as an internal guide, followed by exact compositing
at output resolution. It uses 40 steps, CFG 1, and one output. The UI obtains
steps and model identity from the authenticated catalog; no model selector,
preview badge, or output-count label appears in the editor.

CUDA numerical checks compared two sample layers with correctly dequantized
BF16 references (relative RMSE about 1%) and confirmed unchanged INT8 storage /
FP32 scales after offloading. These are loader checks, not an overall image
quality comparison against the full BF16 checkpoint. Native smoke tests passed
text-to-image, character editing, three differently sized source images plus a
mask, exact unchanged pixels outside the mask, and a repeated edit.

Measured on cuda:1: cold character edit 73.5 seconds, warm text-to-image 19.4
seconds, cold three-image masked edit 86.8 seconds, warm repeated edit 24.5
seconds. Peak Torch allocation ranged from 8.8 to 18.2 GiB in these samples.
The worker is restored after tests; timing excludes queue waiting. Qwen remains
restricted to the existing private tester allowlist.

## Earlier Klein validation

The five-case local benchmark (`scripts/benchmark_klein_editing.py` in the worker
repo) covers generation, character editing, three differently sized images,
masked edits, and a repeated edit. Its source is a local test fixture and is not
committed. On the 5090, the initial text-to-image call took 22.8 seconds including
4.6 seconds of model loading; subsequent edits took 7.6–12.4 seconds. Peak Torch
allocation was 7.83–9.26 GiB. The mask check asserts exact equality outside the
painted region after source resizing. Results retained representative quills,
eye color, pose, markings and outfit details; these samples are an evaluation,
not a universal quality guarantee.

Before process reuse, the real API/worker queue test passed on `cuda:1`. Under concurrent site
load its cold model load and inference took 63.7 seconds (23.5 load + 40.2
inference), with roughly 89 seconds between worker dispatch and database
completion including offload/process overhead. A subsequent ordinary
four-image SDXL job completed on the same worker. The Characters browser test
saved and reopened a temporary look, verified identical pixels and an unchanged
source/default look, retried a failed save, and removed the temporary look.

After process reuse, the isolated adapter benchmark measured 30.0 seconds cold
and 9.2 / 8.9 seconds for subsequent edits, including its IPC and image delivery.
Matching seeds produced identical pixels across cold/warm calls. Idle Torch
allocation was about 32 MiB, versus roughly 9 GiB at peak; model weights reside
on CPU between jobs. A deliberately invalid request discarded its child, and a
subsequent request succeeded in a fresh child. These timings exclude queue wait
and are not a guarantee under concurrent site load.

The optimized live queue check measured 50.5 seconds for the first request and
14.3 seconds for the next request after an intervening ordinary image job
(10.1 seconds of Klein inference). Normal SDXL generation also completed after
that second edit. Queue waiting time is excluded. Priority billing was exercised
through the real browser/API: 20 credits deducted and fully refunded on pending
cancellation; an outdated 15-credit quote was rejected with HTTP 409 without a
charge. Desktop/mobile pricing controls were checked in both themes.

Tests cover private access, request limits, missing inputs, reference order,
mask preservation, cancellation, account changes, generator-state preservation,
and character recipe/provenance separation. Chrome checks cover the shared
editor on desktop/mobile in Sonic Blue and Navy. Keep evaluation enabled only
for testers until the site's character-quality review is complete.

Official sources:
[model and Apache-2.0 license](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B),
[native Diffusers pipeline](https://huggingface.co/docs/diffusers/main/api/pipelines/flux2_klein).
