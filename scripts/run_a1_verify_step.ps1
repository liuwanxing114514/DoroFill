# A1 timed verification runner. Single step per invocation. No retry.
param(
  [Parameter(Mandatory = $true)]
  [ValidateSet("V1", "V2a", "V2b", "V3")]
  [string]$Step,
  [string]$Python = "D:\app\envs\dorofill-rocm-721-a1\Scripts\python.exe",
  [string]$RepoRoot = "",
  [string]$OutDir = "",
  [int]$TimeoutSec = 60
)

$ErrorActionPreference = "Continue"
if (-not $RepoRoot) { $RepoRoot = Split-Path -Parent $PSScriptRoot }
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot ("logs\a1_rocm721_official\" + $Step) }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$probeMap = @{
  V1  = "a1_v1_import_torch.py"
  V2a = "a1_v2a_is_available.py"
  V2b = "a1_v2b_device_count.py"
  V3  = "a1_v3_select_9070.py"
}
$doneMap = @{
  V1  = "A1V1_DONE"
  V2a = "A1V2A_DONE"
  V2b = "A1V2B_DONE"
  V3  = "A1V3_DONE"
}

$Probe = Join-Path $PSScriptRoot $probeMap[$Step]
$stdoutPath = Join-Path $OutDir "stdout.txt"
$stderrPath = Join-Path $OutDir "stderr.txt"
$summaryPath = Join-Path $OutDir "summary.txt"
$utf8 = New-Object System.Text.UTF8Encoding($false)

function Get-LastToken([string]$Text, [string]$Prefix) {
  $last = $null
  foreach ($line in ($Text -split "`r?`n")) {
    if ($line -match ("^" + [regex]::Escape($Prefix))) { $last = $line.Trim() }
  }
  return $last
}

function Wait-ProcessGone([int]$ProcessId, [int]$TimeoutMs = 5000) {
  $sw = [Diagnostics.Stopwatch]::StartNew()
  while ($sw.ElapsedMilliseconds -lt $TimeoutMs) {
    if (-not (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue)) { return $true }
    Start-Sleep -Milliseconds 100
  }
  return -not [bool](Get-Process -Id $ProcessId -ErrorAction SilentlyContinue)
}

function Read-TextFileSafe([string]$Path) {
  $o = [ordered]@{ text = ""; error = $null }
  try { if (Test-Path -LiteralPath $Path) { $o.text = [IO.File]::ReadAllText($Path) } }
  catch { $o.error = $_.Exception.Message }
  return [pscustomobject]$o
}

if (-not (Test-Path -LiteralPath $Python)) { throw "A1 python not found: $Python" }
if (-not (Test-Path -LiteralPath $Probe)) { throw "Probe not found: $Probe" }

Write-Host "=== A1-$Step timeout=${TimeoutSec}s python=$Python ==="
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
    Write-Host "TIMEOUT: killing $($proc.Id)"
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
$prefix = switch ($Step) {
  "V1" { "A1V1_" } "V2a" { "A1V2A_" } "V2b" { "A1V2B_" } "V3" { "A1V3_" }
}
$last = Get-LastToken $so.text $prefix
if (-not $last) { $last = Get-LastToken $se.text $prefix }
if (-not $last) { $last = "(none)" }

$summary = @(
  "step=A1-$Step"
  "python=$Python"
  "timed_out=$timedOut"
  "exit_code=$exitCode"
  "last_stage=$last"
  "stdout_read_error=$($so.error)"
  "stderr_read_error=$($se.error)"
  "note=single run; stop on hang/AV; do not continue if failed; llm-rocm untouched"
)
try { [IO.File]::WriteAllLines($summaryPath, $summary, $utf8); Write-Host "Wrote $summaryPath" }
catch { Write-Host "SUMMARY_WRITE_FAILED $($_.Exception.Message)"; $summary | ForEach-Object { Write-Host $_ } }

Write-Host "last_stage=$last"
Write-Host "timed_out=$timedOut"
Write-Host "exit_code=$exitCode"
Write-Host "stdout:"; Write-Host $so.text
if ($se.text.Trim()) { Write-Host "stderr:"; Write-Host $se.text }

$done = $doneMap[$Step]
if ($timedOut) { [Environment]::Exit(2) }
if (($last -eq $done) -and ($exitCode -eq 0)) { [Environment]::Exit(0) }
[Environment]::Exit(1)
