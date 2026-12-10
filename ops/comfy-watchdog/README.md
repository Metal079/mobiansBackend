# ComfyUI recovery on OMEN

`watchdog.py` runs outside ComfyUI and checks `/system_stats` and `/queue` every
30 seconds. A live Python process with a broken CUDA health endpoint is unhealthy.
It recovers an idle unhealthy backend after two minutes, or an absent process
immediately. An unresponsive backend gets five minutes; queued/running work gets
the worker's existing two-hour generation timeout. Healthy long generations are
never restarted just for being slow.

Recovery matches the exact Python interpreter, `main.py`, and port. It preserves
input/output/model paths, checks for Desktop's own relaunch, and refuses to start
over an unrelated listener. There is a five-minute startup grace and a persisted
limit of three restart attempts per hour. It does not reboot Windows or reset GPUs.

## Activate once on OMEN

The files are staged at
`C:\Users\metal\AppData\Local\Comfy-Desktop\MobiansWatchdog` on OMEN.
Run from an Administrator PowerShell on that machine:

```powershell
& "$env:LOCALAPPDATA\Comfy-Desktop\MobiansWatchdog\Install-Watchdog.ps1"
```

The installer validates paths/dependencies, asks locally for the Windows account
password (not a Hello PIN), and registers/starts `\Mobians\comfyui`. Credentials
are stored by Windows Task Scheduler, not in these files. `-CheckOnly` performs
preflight without registration. No activation has occurred until this installer
finishes successfully on OMEN.

The task starts 60 seconds after boot, runs without a time limit, and restarts
after watchdog exits. Logs and current state are under `MobiansWatchdog\logs`.
For intentional maintenance, create `MobiansWatchdog\PAUSED`; remove it to resume.
Do not start another watchdog manually alongside the scheduled task.

## Verification

`test_watchdog.py` covers persistent HTTP 500, startup grace, restart limits,
active-job protection, process identity, and real recovery of a disposable Python
process while an unrelated Python process survives. These tests do not touch
production ComfyUI. Live boot/recovery validation must also be completed on OMEN.
