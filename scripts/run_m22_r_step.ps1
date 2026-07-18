# Shared-style timed probe runner for R2a / R2b / R3.
# Hardened: kill child, wait gone, 400ms, safe read, no retry, write summary.
param(
  [Parameter(Mandatory = $true)][ValidateSet("R2a", "R2b", "R3")][string]$Step,
  [string]$Python = "D:\app\envs\llm-rocm\Scripts\python.exe",
  [string]$RepoRoot = "",
  [string]$OutDir = "",
  [int]$TimeoutSec = 60
)

$ErrorActionPreference = "Continue"
if (-not $RepoRoot) { $RepoRoot = Split-Path -Parent $PSScriptRoot }
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot ("logs\m22_driver_retest\" + $Step) }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$scriptMap = @{
  R2a = "m22_r2a_is_available.py"
  R2b = "m22_r2b_device_count.py"
  R3  = "m22_r3_select_9070.py"
}
$doneToken = @{
  R2a = "R2A_4_DONE"
  R2b = "R2B_4_DONE"
  R3  = "R3_4_DONE"
}

$Probe = Join-Path $PSScriptRoot $scriptMap[$Step]
$stdoutPath = Join-Path $OutDir "stdout.txt"
$stderrPath = Join-Path $OutDir "stderr.txt"
$summaryPath = Join-Path $OutDir "summary.txt"
$utf8 = New-Object System.Text.UTF8Encoding($false)

function Get-LastStage([string]$Text, [string]$Prefix) {
  $last = $null
  foreach ($line in ($Text -split "`r?`n")) {
    if ($line -match ("^" + $Prefix + "\d+_") -or $line -match ("^" + $Prefix + "SELECT_") -or $line -match ("^" + $Prefix + "FAIL") -or $line -match ("^" + $Prefix + "DONE")) {
      $last = $line.Trim()
    }
  }
  return $last
}

function Wait-ProcessGone([int]$ProcessId, [int]$TimeoutMs = 5000) {
  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  while ($sw.ElapsedMilliseconds -lt $TimeoutMs) {
    if (-not (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue)) { return $true }
    Start-Sleep -Milliseconds 100
  }
  return -not [bool](Get-Process -Id $ProcessId -ErrorAction SilentlyContinue)
}

function Read-TextFileSafe([string]$Path) {
  $o = [ordered]@{ text = ""; error = $null }
  try {
    if (Test-Path -LiteralPath $Path) { $o.text = [IO.File]::ReadAllText($Path) }
  } catch { $o.error = $_.Exception.Message }
  return [pscustomobject]$o
}

if (-not (Test-Path -LiteralPath $Python)) { throw "Python not found: $Python" }
if (-not (Test-Path -LiteralPath $Probe)) { throw "Probe not found: $Probe" }

Write-Host ("=== " + $Step + " timed probe timeout=" + $TimeoutSec + "s (single run) ===")
Remove-Item -LiteralPath $stdoutPath, $stderrPath -Force -ErrorAction SilentlyContinue

$proc = $null
$timedOut = $false
$exitCode = $null
try {
  $proc = Start-Process -FilePath $Python -ArgumentList @($Probe) `
    -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
  if (-not $proc.WaitForExit($TimeoutSec * 1000)) {
    $timedOut = $true
    Write-Host ("TIMEOUT: killing PID " + $proc.Id)
    try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch {}
    try { $proc.WaitForExit(5000) | Out-Null } catch {}
    [void](Wait-ProcessGone -ProcessId $proc.Id -TimeoutMs 5000)
  } else {
    $exitCode = $proc.ExitCode
  }
}
finally {
  if ($proc -and -not $proc.HasExited) {
    try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch {}
    try { $proc.WaitForExit(5000) | Out-Null } catch {}
    if ($proc.Id) { [void](Wait-ProcessGone -ProcessId $proc.Id -TimeoutMs 5000) }
  }
  Start-Sleep -Milliseconds 400
}

$so = Read-TextFileSafe $stdoutPath
$se = Read-TextFileSafe $stderrPath
$prefix = switch ($Step) { "R2a" { "R2A_" } "R2b" { "R2B_" } "R3" { "R3_" } }
$lastStage = Get-LastStage $so.text $prefix
if (-not $lastStage) { $lastStage = Get-LastStage $se.text $prefix }
if (-not $lastStage) { $lastStage = "(none)" }

$summary = @(
  "step=$Step"
  "timed_out=$timedOut"
  "exit_code=$exitCode"
  "last_stage=$lastStage"
  "stdout_path=$stdoutPath"
  "stderr_path=$stderrPath"
  "stdout_read_error=$($so.error)"
  "stderr_read_error=$($se.error)"
  "note=single run; no retry; stop on hang/AV; do not proceed to next step if failed"
)
try {
  [IO.File]::WriteAllLines($summaryPath, $summary, $utf8)
  Write-Host "Wrote $summaryPath"
} catch {
  Write-Host ("SUMMARY_WRITE_FAILED: " + $_.Exception.Message)
  $summary | ForEach-Object { Write-Host $_ }
}

Write-Host "last_stage=$lastStage"
Write-Host "timed_out=$timedOut"
Write-Host "exit_code=$exitCode"
Write-Host "stdout:"
Write-Host $so.text
if ($se.text.Trim().Length -gt 0) { Write-Host "stderr:"; Write-Host $se.text }

$done = $doneToken[$Step]
if ($timedOut) { [Environment]::Exit(2) }
if (($lastStage -eq $done) -and ($exitCode -eq 0)) { [Environment]::Exit(0) }
[Environment]::Exit(1)
