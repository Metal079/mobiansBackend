[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$taskPath = '\Mobians\'
$taskName = 'lora-downloader'
$description = 'Mobians LoRA downloader; managed by ops/lora-downloader/Install-DownloaderTask.ps1'
$account = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$supervisorPath = 'D:\mobians_api\scripts\windows-startup\supervise.py'
$configPath = Join-Path $PSScriptRoot 'services.json'
$pythonPath = 'D:\mobians_front_backend\mobiansBackend\venv\Scripts\python.exe'
$pythonwPath = 'D:\mobians_front_backend\mobiansBackend\venv\Scripts\pythonw.exe'

foreach ($file in @($supervisorPath, $configPath, $pythonPath, $pythonwPath)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "Required file missing: $file"
    }
}

# Validate with the same loader used by the existing production supervisors.
& $pythonPath -c 'import sys; sys.path.insert(0, sys.argv[1]); import supervise; supervise.load_service(sys.argv[2], "lora-downloader"); print("Downloader supervisor configuration verified")' (Split-Path $supervisorPath -Parent) $configPath
if ($LASTEXITCODE -ne 0) { throw 'Supervisor configuration validation failed.' }

$existing = Get-ScheduledTask -TaskPath $taskPath -TaskName $taskName -ErrorAction SilentlyContinue
if ($existing -and $existing.Description -ne $description) {
    throw 'An unrelated task already uses the downloader task name.'
}
if ($existing -and $existing.State -eq 'Running') {
    Write-Output 'Downloader task is already running.'
    return
}
if (Get-NetTCPConnection -LocalPort 9002 -State Listen -ErrorAction SilentlyContinue) {
    throw 'A downloader is already listening on port 9002; refusing to create a duplicate.'
}

$arguments = '"{0}" --config "{1}" --service lora-downloader' -f $supervisorPath, $configPath
$action = New-ScheduledTaskAction -Execute $pythonwPath -Argument $arguments -WorkingDirectory 'D:\mobians_front_backend\mobiansBackend'
$principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive -RunLevel Limited
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $account
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
Register-ScheduledTask -TaskPath $taskPath -TaskName $taskName -Description $description -Action $action -Principal $principal -Trigger $trigger -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskPath $taskPath -TaskName $taskName
Write-Output "Started $taskPath$taskName for $account; the supervisor restarts exited workers after 30 seconds."
