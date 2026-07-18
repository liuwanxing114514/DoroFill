# Minimal staged torch import probe + read-only _rocm_sdk_core\bin inventory.
# Does NOT call torch.cuda.*. Does NOT replace DLLs or change env.
param(
  [string]$Python = "D:\app\envs\llm-rocm\Scripts\python.exe",
  [string]$RepoRoot = "",
  [string]$OutDir = "",
  [int]$TimeoutSec = 30
)

$ErrorActionPreference = "Continue"

if (-not $RepoRoot) {
  $RepoRoot = Split-Path -Parent $PSScriptRoot
}
if (-not $OutDir) {
  $OutDir = Join-Path $RepoRoot "logs\m22_import_stage_probe"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$Probe = Join-Path $PSScriptRoot "m22_import_stage_probe.py"
$stdoutPath = Join-Path $OutDir "stdout.txt"
$stderrPath = Join-Path $OutDir "stderr.txt"
$summaryPath = Join-Path $OutDir "summary.txt"
$inventoryPath = Join-Path $OutDir "rocm_sdk_core_bin_inventory.txt"
$inventoryJson = Join-Path $OutDir "rocm_sdk_core_bin_inventory.json"

function Get-LastStage([string]$Text) {
  $last = $null
  foreach ($line in ($Text -split "`r?`n")) {
    if ($line -match '^STAGE_\d+_') {
      $last = $line.Trim()
    }
  }
  return $last
}

function Get-PeInfo([string]$Path) {
  $obj = [ordered]@{
    path             = $Path
    exists           = $false
    length           = $null
    file_version     = $null
    product_version  = $null
    sha256           = $null
    error            = $null
  }
  try {
    if (-not (Test-Path -LiteralPath $Path)) { return [pscustomobject]$obj }
    $item = Get-Item -LiteralPath $Path
    $vi = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($Path)
    $obj.exists = $true
    $obj.length = [int64]$item.Length
    $obj.file_version = $vi.FileVersion
    $obj.product_version = $vi.ProductVersion
    $obj.sha256 = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
  } catch {
    $obj.error = $_.Exception.Message
  }
  return [pscustomobject]$obj
}

Write-Host "=== Read-only _rocm_sdk_core\bin inventory ==="
$sdkBin = "D:\app\envs\llm-rocm\Lib\site-packages\_rocm_sdk_core\bin"
$invLines = New-Object System.Collections.Generic.List[string]
$invFiles = @()
$invLines.Add("directory: $sdkBin") | Out-Null
if (Test-Path -LiteralPath $sdkBin) {
  $pattern = 'amdhip64|amd_comgr|hipblas|rocblas|hsa|miopen|rccl|hipfft|hiprand|hipspars'
  $files = Get-ChildItem -LiteralPath $sdkBin -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match $pattern }
  foreach ($f in $files) {
    $info = Get-PeInfo $f.FullName
    $invFiles += ,$info
    $invLines.Add(("- " + $info.path)) | Out-Null
    $invLines.Add(("  length=" + $info.length + " FileVersion=" + $info.file_version + " ProductVersion=" + $info.product_version)) | Out-Null
    $invLines.Add(("  sha256=" + $info.sha256)) | Out-Null
  }
  if (@($files).Count -eq 0) {
    $invLines.Add("(no matching related DLLs)") | Out-Null
  }
} else {
  $invLines.Add("ERROR: directory missing") | Out-Null
}

$utf8 = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllLines($inventoryPath, $invLines.ToArray(), $utf8)
$invObj = [ordered]@{
  directory = $sdkBin
  files     = $invFiles
}
[System.IO.File]::WriteAllText($inventoryJson, ($invObj | ConvertTo-Json -Depth 6), $utf8)
Write-Host "Wrote $inventoryPath"
Write-Host "Wrote $inventoryJson"

Write-Host ""
Write-Host "=== Staged import probe (timeout=${TimeoutSec}s, no torch.cuda.*) ==="
if (-not (Test-Path -LiteralPath $Python)) { throw "Python not found: $Python" }
if (-not (Test-Path -LiteralPath $Probe)) { throw "Probe not found: $Probe" }

Remove-Item -LiteralPath $stdoutPath, $stderrPath -Force -ErrorAction SilentlyContinue

function Wait-ProcessGone([int]$ProcessId, [int]$TimeoutMs = 5000) {
  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  while ($sw.ElapsedMilliseconds -lt $TimeoutMs) {
    $alive = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
    if (-not $alive) { return $true }
    Start-Sleep -Milliseconds 100
  }
  return -not [bool](Get-Process -Id $ProcessId -ErrorAction SilentlyContinue)
}

function Read-TextFileSafe([string]$Path) {
  $out = [ordered]@{ text = ""; error = $null }
  try {
    if (Test-Path -LiteralPath $Path) {
      $out.text = [System.IO.File]::ReadAllText($Path)
    }
  } catch {
    $out.error = $_.Exception.Message
  }
  return [pscustomobject]$out
}

$proc = $null
$timedOut = $false
$exitCode = $null
$stdoutReadError = $null
$stderrReadError = $null
try {
  # Single run only — do not retry import probe.
  $proc = Start-Process -FilePath $Python -ArgumentList @($Probe) `
    -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput $stdoutPath `
    -RedirectStandardError $stderrPath
  $finished = $proc.WaitForExit($TimeoutSec * 1000)
  if (-not $finished) {
    $timedOut = $true
    Write-Host "TIMEOUT: killing PID $($proc.Id)"
    try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch { }
    try { $proc.WaitForExit(5000) | Out-Null } catch { }
    [void](Wait-ProcessGone -ProcessId $proc.Id -TimeoutMs 5000)
  } else {
    $exitCode = $proc.ExitCode
  }
}
finally {
  if ($proc -and -not $proc.HasExited) {
    try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch { }
    try { $proc.WaitForExit(5000) | Out-Null } catch { }
    if ($proc.Id) { [void](Wait-ProcessGone -ProcessId $proc.Id -TimeoutMs 5000) }
  }
  # Allow redirected file handles to release before reading.
  Start-Sleep -Milliseconds 400
}

$stdout = ""
$stderr = ""
$stdoutResult = Read-TextFileSafe $stdoutPath
$stderrResult = Read-TextFileSafe $stderrPath
$stdout = $stdoutResult.text
$stderr = $stderrResult.text
$stdoutReadError = $stdoutResult.error
$stderrReadError = $stderrResult.error

$lastStage = Get-LastStage $stdout
if (-not $lastStage) { $lastStage = Get-LastStage $stderr }
if (-not $lastStage) { $lastStage = "(none)" }

$summary = @(
  "timed_out=$timedOut"
  "exit_code=$exitCode"
  "last_stage=$lastStage"
  "stdout_path=$stdoutPath"
  "stderr_path=$stderrPath"
  "stdout_read_error=$stdoutReadError"
  "stderr_read_error=$stderrReadError"
  "inventory_path=$inventoryPath"
  "note=single import probe run; no retry; no torch.cuda.*; no DLL replacement; M2.2 paused"
)
try {
  [System.IO.File]::WriteAllLines($summaryPath, $summary, $utf8)
  Write-Host "Wrote $summaryPath"
} catch {
  Write-Host ("SUMMARY_WRITE_FAILED: " + $_.Exception.Message)
  foreach ($s in $summary) { Write-Host $s }
}

Write-Host "last_stage=$lastStage"
Write-Host "timed_out=$timedOut"
Write-Host "exit_code=$exitCode"
if ($stdoutReadError) { Write-Host ("stdout_read_error=" + $stdoutReadError) }
if ($stderrReadError) { Write-Host ("stderr_read_error=" + $stderrReadError) }
Write-Host "stdout:"
Write-Host $stdout
if ($stderr -and $stderr.Trim().Length -gt 0) {
  Write-Host "stderr:"
  Write-Host $stderr
}

# Exit codes: 0 = STAGE_3_DONE; 2 = timeout; 1 = other failure.
# Do not re-run the import probe.
if ($timedOut) { [Environment]::Exit(2) }
if ($lastStage -eq "STAGE_3_DONE" -and $exitCode -eq 0) { [Environment]::Exit(0) }
[Environment]::Exit(1)
