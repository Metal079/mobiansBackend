# Website and generation alerts in the existing image info bot

The updated files are saved in `/home/metal/MobiansDiscordImageBot` on
`metal-MINI-S.local`: `index.py` and `generation_monitor.py`. Start/restart that
existing bot as usual to activate the monitor. It reuses the existing bot session,
requests, psycopg and discord packages, and its database credentials.

DMs go only to `143845908830748672`. An initial enabled message includes current
check statuses. Checks run every 30 seconds; outages are debounced for 60 seconds;
unresolved issues get a reminder every 30 minutes. Each component gets its own
BACK ONLINE message after two consecutive healthy checks. Delivery state persists
in `.generation-monitor-state.json`; failed DMs retry.

| Check | Signals |
| --- | --- |
| Website | Public site returns the Angular application, rather than an error page |
| Generation API | `/readiness_check` confirms API, database and model-settings readiness |
| Queue monitoring | Read-only access to the existing generation database |
| Images, editing and upscaling | No successful completion for 10 minutes despite demand; a processing job exceeds 15 minutes; or a model/job-type has 3 consecutive recent failures, or at least 5 failures comprising half its recent results |
| Model memory admission | An unresolved row in `image_worker_admission_state` persists for 60 seconds; separate incident per worker/model, unaffected by other successful generations |
| Video | `/video/config` reports worker heartbeat, dependency health and submission availability; pending jobs wait 2 minutes without processing; or a processing video exceeds 30 minutes |

An empty image queue is idle, not broken, and cannot establish recovery of a
reported image failure. Recovery also requires a successful result after the
incident. This monitor does not create synthetic jobs, so it cannot prove idle
image workers can generate before demand arrives. Timing thresholds report
suspected stalls; unusually slow jobs may also trigger them. Image activity uses
the existing `last_updated_date`, which also changes on non-status updates.

Video is monitored through worker/service state, without contacting OMEN. Planned
maintenance suppresses reminders and is not announced as recovery; a previously
reported outage still gets a BACK ONLINE message when service returns. API failure
does not falsely resolve a video outage. This monitor does not restart services;
the optional local ComfyUI watchdog is a separate recovery mechanism.

Run the bot with its normal token and `DBHOST`, `DBNAME`, `DBUSER`, `DBPASS`
environment. Checks do not submit jobs, charge credits, read prompts/images or
modify queues. The bot must remain running and able to reach the recipient's DMs.
For a read-only check with the same environment:

```sh
python generation_monitor.py --once
```

The source copy is `mobiansBackend/generation_monitor.py`. To patch another copy,
run `install_bot_monitor.py --bot index.py --module generation_monitor.py --check`,
then omit `--check`. The installer backs up the entry point and preserves other
code. The MINI-S source was backed up before editing at
`artifacts/video-outage-20260927/index.remote.before.py`.

For model-memory incidents, apply migration
`migrations/057_image_worker_admission_state.sql` before deploying the updated
image workers and this monitor. Workers preserve first blockage time and attempts
across retries/restarts and publish incident changes using their existing database
connection. Passing admission on that same worker/model resolves the row. Monitor
alerts use the original blockage time, retain the existing reminder interval, and
require two healthy observations of that specific incident before BACK ONLINE.
The alert includes worker/model, blocked duration, attempts, job ID, and the actual
memory-admission reason. No prompt or image content is stored in the incident.
