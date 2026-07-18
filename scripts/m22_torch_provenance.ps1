# Minimal read-only torch provenance (no import torch, no CUDA, no JSON).
# Safe to delete. Total budget ~20s; each external pip call <=10s.
param(
  [string]$Python = "D:\app\envs\llm-rocm\Scripts\python.exe",
  [string]$RepoRoot = "",
  [string]$OutDir = "",
  [int]$PipTimeoutSec = 10,
  [int]$TotalTimeoutSec = 20
)

$ErrorActionPreference = "Continue"
$script:StartedAt = Get-Date
$script:ChildPids = New-Object System.Collections.Generic.List[int]

if (-not $RepoRoot) { $RepoRoot = Split-Path -Parent $PSScriptRoot }
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot "logs\m22_pip_rocm_provenance" }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$outFile = Join-Path $OutDir "torch_provenance.txt"

$sitePackages = "D:\app\envs\llm-rocm\Lib\site-packages"
$lines = New-Object System.Collections.Generic.List[string]
function L([string]$t) { $script:lines.Add($t) | Out-Null }
function BudgetOk { return (((Get-Date) - $script:StartedAt).TotalSeconds -lt $TotalTimeoutSec) }

function Stop-Kids {
  foreach ($id in @($script:ChildPids)) {
    try {
      $p = Get-Process -Id $id -ErrorAction SilentlyContinue
      if ($p -and -not $p.HasExited) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }
    } catch {}
  }
  $script:ChildPids.Clear()
}

function Invoke-PipTimed([string[]]$PipArgs, [int]$TimeoutSec) {
  $r = [ordered]@{ ok = $false; exit_code = $null; stdout = ""; stderr = ""; timed_out = $false; error = $null }
  $so = Join-Path $OutDir ("tp_stdout_{0}.txt" -f [guid]::NewGuid().ToString("n"))
  $se = Join-Path $OutDir ("tp_stderr_{0}.txt" -f [guid]::NewGuid().ToString("n"))
  try {
    $p = Start-Process -FilePath $Python -ArgumentList (@("-m", "pip") + $PipArgs) `
      -PassThru -WindowStyle Hidden -RedirectStandardOutput $so -RedirectStandardError $se
    $script:ChildPids.Add($p.Id) | Out-Null
    if (-not $p.WaitForExit($TimeoutSec * 1000)) {
      $r.timed_out = $true
      $r.error = "timed out after ${TimeoutSec}s"
      try { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } catch {}
      try { $p.WaitForExit(3000) | Out-Null } catch {}
      Start-Sleep -Milliseconds 300
    } else {
      $r.exit_code = $p.ExitCode
      $r.ok = ($p.ExitCode -eq 0)
    }
    try { if (Test-Path $so) { $r.stdout = [IO.File]::ReadAllText($so) } } catch { $r.error = "stdout read: $($_.Exception.Message)" }
    try { if (Test-Path $se) { $r.stderr = [IO.File]::ReadAllText($se) } } catch { $r.error = "stderr read: $($_.Exception.Message)" }
  } catch {
    $r.error = $_.Exception.Message
  } finally {
    Remove-Item -LiteralPath $so, $se -Force -ErrorAction SilentlyContinue
    Stop-Kids
  }
  return [pscustomobject]$r
}

try {
  L "=== torch provenance (read-only) ==="
  L ("generated_at: " + (Get-Date).ToString("o"))
  L ("python: " + $Python)
  L ("constraints: no import torch; no cuda; no env changes")
  L ("version_alignment_note: system ROCm 7.1 vs env rocm_sdk_core 7.2.1 are separate distributions; FileVersion alone != mix_risk")
  L ("prior_labels: version_alignment=evidence_insufficient; runtime_compatibility_risk=high")
  L ""

  if (-not (Test-Path -LiteralPath $Python)) { throw "Python not found: $Python" }

  # 1) Find torch-*.dist-info
  Write-Host "[1/4] Find torch-*.dist-info"
  $torchDist = Get-ChildItem -LiteralPath $sitePackages -Directory -Filter "torch-*.dist-info" -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
  if (-not $torchDist) {
    L "torch-*.dist-info: NOT FOUND"
  } else {
    L ("torch_dist_info: " + $torchDist.FullName)
    L ("dist_info_created: " + $torchDist.CreationTime.ToString("o"))
    L ("dist_info_modified: " + $torchDist.LastWriteTime.ToString("o"))
  }
  L ""

  # 2) METADATA / direct_url / INSTALLER / WHEEL
  Write-Host "[2/4] Read METADATA / WHEEL / INSTALLER / direct_url.json"
  if ($torchDist -and (BudgetOk)) {
    $metaPath = Join-Path $torchDist.FullName "METADATA"
    if (Test-Path -LiteralPath $metaPath) {
      L "## METADATA (selected fields)"
      try {
        $meta = Get-Content -LiteralPath $metaPath -ErrorAction Stop
        foreach ($line in $meta) {
          if ($line -match '^(Name|Version|Requires-Python):\s*(.*)$') {
            L ($Matches[1] + ": " + $Matches[2].Trim())
          }
          if ($line -match '^Requires-Dist:\s*(.*)$') {
            L ("Requires-Dist: " + $Matches[1].Trim())
          }
        }
      } catch {
        L ("METADATA read error: " + $_.Exception.Message)
      }
    } else {
      L "METADATA: missing"
    }
    L ""
    foreach ($fname in @("direct_url.json", "INSTALLER", "WHEEL")) {
      $p = Join-Path $torchDist.FullName $fname
      L ("## " + $fname)
      if (Test-Path -LiteralPath $p) {
        try {
          L ((Get-Content -LiteralPath $p -Raw -ErrorAction Stop).TrimEnd())
        } catch {
          L ("read error: " + $_.Exception.Message)
        }
      } else {
        L "(missing)"
      }
      L ""
    }

    # 3) RECORD entries for torch_hip / c10_hip
    Write-Host "[3/4] RECORD torch_hip.dll / c10_hip.dll"
    $recordPath = Join-Path $torchDist.FullName "RECORD"
    L "## RECORD hits (torch/lib/torch_hip.dll, c10_hip.dll)"
    if (Test-Path -LiteralPath $recordPath) {
      try {
        $hits = Select-String -Path $recordPath -Pattern 'torch/lib/torch_hip\.dll|torch/lib/c10_hip\.dll' -SimpleMatch:$false -ErrorAction Stop
        if (-not $hits) { L "(no hits)" }
        else { foreach ($h in $hits) { L $h.Line } }
      } catch {
        L ("RECORD read error: " + $_.Exception.Message)
      }
    } else {
      L "RECORD: missing"
    }
    L ""
  } else {
    L "Skipped METADATA/RECORD (no dist-info or timeout budget)"
    L ""
  }

  # 4) pip show torch (timed)
  Write-Host "[4/4] python -m pip show torch"
  L "## python -m pip show torch"
  if (BudgetOk) {
    $remaining = [math]::Max(1, [int]($TotalTimeoutSec - ((Get-Date) - $script:StartedAt).TotalSeconds))
    $t = [math]::Min($PipTimeoutSec, $remaining)
    $r = Invoke-PipTimed -PipArgs @("show", "torch") -TimeoutSec $t
    L ("timed_out=" + $r.timed_out + " exit_code=" + $r.exit_code + " error=" + $r.error)
    if ($r.stdout) { L $r.stdout.TrimEnd() }
    if ($r.stderr) { L ("stderr: " + $r.stderr.TrimEnd()) }
  } else {
    L "SKIPPED: total timeout budget exhausted"
  }
  L ""

  L "## Interpretation hints (no repairs)"
  L "- If torch is 2.9.1+rocm7.2.1 from same-batch local wheel as torchvision/rocm_sdk_core 7.2.1: package batch looks consistent."
  L "- Then focus shifts to rocm_sdk_core 7.2.1 runtime vs current driver/device compatibility (runtime_compatibility_risk=high)."
  L "- System ROCm 7.1 vs env 7.2.1 alone does NOT imply install mix_risk."
  L ""
  L "=== END ==="

  $utf8 = New-Object System.Text.UTF8Encoding($false)
  [IO.File]::WriteAllLines($outFile, $lines.ToArray(), $utf8)
  Write-Host "Wrote $outFile"
}
catch {
  try {
    L ("FATAL: " + $_.Exception.Message)
    L "=== END ==="
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    [IO.File]::WriteAllLines($outFile, $lines.ToArray(), $utf8)
  } catch {}
  Write-Host ("FATAL: " + $_.Exception.Message)
}
finally {
  Stop-Kids
  Get-Job -ErrorAction SilentlyContinue | Stop-Job -Force -ErrorAction SilentlyContinue
  Get-Job -ErrorAction SilentlyContinue | Remove-Job -Force -ErrorAction SilentlyContinue
}

[Environment]::Exit(0)
