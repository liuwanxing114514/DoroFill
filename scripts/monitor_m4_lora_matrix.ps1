param(
  [string]$RunName = "v1_20260716_r1_frozen_retry2",
  [int]$IntervalSeconds = 30
)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$RunRoot = Join-Path $RepoRoot "data\doro\train\m4_v1_training_runs\$RunName"
$StatusPath = Join-Path $RunRoot "MATRIX_STATUS.json"
$MonitorPath = Join-Path $RunRoot "MONITOR.csv"
$missingProcessSamples = 0

if (!(Test-Path -LiteralPath $StatusPath)) { throw "Missing matrix status: $StatusPath" }

while ($true) {
  $now = Get-Date
  try { $status = Get-Content -LiteralPath $StatusPath -Raw -Encoding utf8 | ConvertFrom-Json }
  catch { Start-Sleep -Seconds 1; continue }

  $python = @(Get-Process python -ErrorAction SilentlyContinue)
  $pythonIds = @($python | ForEach-Object { $_.Id })
  if ($status.state -eq "training" -and $python.Count -eq 0) { $missingProcessSamples++ } else { $missingProcessSamples = 0 }

  $gpuCompute = 0.0
  $gpuDedicated = 0.0
  try {
    $engine = Get-Counter '\GPU Engine(*)\Utilization Percentage' -SampleInterval 1 -MaxSamples 2
    $computeValues = @($engine.CounterSamples | Where-Object {
      $_.InstanceName -match '^pid_(\d+)_' -and $pythonIds -contains [int]$Matches[1] -and $_.InstanceName -match 'engtype_compute'
    } | ForEach-Object { $_.CookedValue })
    if ($computeValues.Count) { $gpuCompute = ($computeValues | Measure-Object -Maximum).Maximum }
    $memory = Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -MaxSamples 1
    $memoryValues = @($memory.CounterSamples | Where-Object {
      $_.InstanceName -match '^pid_(\d+)_' -and $pythonIds -contains [int]$Matches[1]
    } | ForEach-Object { $_.CookedValue })
    if ($memoryValues.Count) { $gpuDedicated = ($memoryValues | Measure-Object -Maximum).Maximum }
  }
  catch { }

  $checkpoints = @(Get-ChildItem -LiteralPath $RunRoot -Recurse -Filter '*.safetensors' -File -ErrorAction SilentlyContinue)
  $logs = @(Get-ChildItem -LiteralPath (Join-Path $RunRoot 'records') -Filter '*.log' -File -ErrorAction SilentlyContinue)
  $errors = @($logs | Select-String -Pattern 'out of memory|\bnan\b|Traceback|No data found|Training failed' -CaseSensitive:$false)
  $activeRun = @($status.runs | Where-Object state -eq 'running' | Select-Object -Last 1)
  $row = [pscustomobject]@{
    timestamp = $now.ToString('o')
    matrix_state = $status.state
    active_steps = if ($activeRun) { $activeRun.steps } else { '' }
    python_processes = $python.Count
    cpu_seconds = [math]::Round(($python | Measure-Object CPU -Sum).Sum, 2)
    working_set_bytes = [int64](($python | Measure-Object WorkingSet64 -Sum).Sum)
    gpu_compute_percent = [math]::Round($gpuCompute, 2)
    gpu_dedicated_bytes = [int64]$gpuDedicated
    checkpoint_count = $checkpoints.Count
    checkpoint_bytes = [int64](($checkpoints | Measure-Object Length -Sum).Sum)
    error_matches = $errors.Count
  }
  if (!(Test-Path -LiteralPath $MonitorPath)) { $row | Export-Csv -LiteralPath $MonitorPath -NoTypeInformation -Encoding utf8 }
  else { $row | Export-Csv -LiteralPath $MonitorPath -NoTypeInformation -Encoding utf8 -Append }
  Write-Output ($row | ConvertTo-Json -Compress)

  if ($status.state -in @('complete','failed')) { exit $(if ($status.state -eq 'complete') { 0 } else { 2 }) }
  if ($errors.Count -gt 0) { Write-Error "Training error pattern detected; see logs"; exit 3 }
  if ($missingProcessSamples -ge 3) { Write-Error "Training state is active but Python processes were absent for three samples"; exit 4 }
  Start-Sleep -Seconds $IntervalSeconds
}
