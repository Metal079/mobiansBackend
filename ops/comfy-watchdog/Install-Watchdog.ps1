param([switch]$CheckOnly)

$ErrorActionPreference = 'Stop'
if ($env:COMPUTERNAME -ne 'OMEN') { throw 'Run this installer on OMEN, the ComfyUI GPU host.' }
$comfyRoot = Join-Path $env:LOCALAPPDATA 'Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI'
$sharedRoot = Join-Path $env:LOCALAPPDATA 'Comfy-Desktop\ComfyUI-Shared'
$pythonExe = Join-Path $comfyRoot '.venv\Scripts\python.exe'
$modelConfig = Join-Path $env:APPDATA 'Comfy Desktop\instance-model-paths\inst-1785812694820.yaml'
$mainScript = Join-Path $comfyRoot 'main.py'
foreach ($required in @($pythonExe, $mainScript, $modelConfig, (Join-Path $PSScriptRoot 'watchdog.py'))) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) { throw "Required file is missing: $required" }
}
& $pythonExe -c 'import psutil, requests'
if ($LASTEXITCODE -ne 0) { throw 'ComfyUI interpreter dependency check failed.' }
$command = @($pythonExe, '-u', $mainScript, '--enable-manager', '--listen', '0.0.0.0', '--port', '8188',
    '--extra-model-paths-config', $modelConfig, '--input-directory', (Join-Path $sharedRoot 'input'),
    '--output-directory', (Join-Path $sharedRoot 'output'))
$configuration = @{ command=$command; working_directory=$comfyRoot; url='http://127.0.0.1:8188' }
if ($CheckOnly) {
    $configuration | ConvertTo-Json -Depth 4
    return
}
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Open PowerShell as administrator on OMEN, then run this installer.'
}
$configPath = Join-Path $PSScriptRoot 'config.json'
$configuration | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $configPath -Encoding UTF8
$action = New-ScheduledTaskAction -Execute $pythonExe -Argument ('-u "{0}" --config "{1}"' -f (Join-Path $PSScriptRoot 'watchdog.py'), $configPath) -WorkingDirectory $PSScriptRoot
$trigger = New-ScheduledTaskTrigger -AtStartup
$trigger.Delay = 'PT60S'
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Write-Host 'Enter your Windows account password locally, not your Hello PIN. Windows stores it for unattended boot recovery.'
$credential = Get-Credential -UserName $identity.Name -Message 'Run the ComfyUI watchdog at boot, even before sign-in'
if ($null -eq $credential) { throw 'Installation cancelled; no task registered.' }
Register-ScheduledTask -TaskPath '\Mobians\' -TaskName 'comfyui' -Action $action -Trigger $trigger -Settings $settings -User $credential.UserName -Password $credential.GetNetworkCredential().Password -RunLevel Highest -Description 'Monitor ComfyUI GPU health and recover the configured backend process' -Force | Out-Null
Start-ScheduledTask -TaskPath '\Mobians\' -TaskName 'comfyui'
Write-Host "ComfyUI watchdog installed and started. Logs: $(Join-Path $PSScriptRoot 'logs')"
Write-Host 'For intentional maintenance, create a file named PAUSED beside watchdog.py; remove it to resume recovery.'
