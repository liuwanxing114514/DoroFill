# M2.2 ROCm / PyTorch DLL read-only diagnostic (hardened, no hang fallback).
# Safe to delete after use. Does NOT call torch.cuda.*.
param(
  [string]$Python = "D:\app\envs\llm-rocm\Scripts\python.exe",
  [string]$RepoRoot = "",
  [string]$OutDir = "",
  [int]$ImportTimeoutSec = 15,
  [int]$TotalTimeoutSec = 60
)

$ErrorActionPreference = "Continue"
$script:ChildPids = New-Object System.Collections.Generic.List[int]
$script:StartedAt = Get-Date
$script:TimedOut = $false

if (-not $RepoRoot) {
  $RepoRoot = Split-Path -Parent $PSScriptRoot
}
if (-not $OutDir) {
  $OutDir = Join-Path $RepoRoot "logs\m22_rocm_dll_diagnostic"
}

$ImportProbe = Join-Path $PSScriptRoot "m22_import_only_modules.py"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$reportTxt = Join-Path $OutDir "report.txt"
$reportJson = Join-Path $OutDir "report.json"
$lines = New-Object System.Collections.Generic.List[string]

function Add-Line([string]$Text) {
  $script:lines.Add($Text) | Out-Null
}

function Write-ProgressStep([string]$Msg) {
  $stamp = (Get-Date).ToString("HH:mm:ss")
  Write-Host ("[{0}] {1}" -f $stamp, $Msg)
  Add-Line ("[{0}] {1}" -f $stamp, $Msg)
}

function Test-BudgetRemaining {
  $elapsed = ((Get-Date) - $script:StartedAt).TotalSeconds
  if ($elapsed -ge $TotalTimeoutSec) {
    $script:TimedOut = $true
    return $false
  }
  return $true
}

function Register-ChildPid([int]$ProcessId) {
  if ($ProcessId -gt 0 -and -not $script:ChildPids.Contains($ProcessId)) {
    $script:ChildPids.Add($ProcessId) | Out-Null
  }
}

function Stop-TrackedChildren {
  foreach ($pidVal in @($script:ChildPids)) {
    try {
      $p = Get-Process -Id $pidVal -ErrorAction SilentlyContinue
      if ($p -and -not $p.HasExited) {
        Stop-Process -Id $pidVal -Force -ErrorAction SilentlyContinue
      }
    } catch { }
  }
  $script:ChildPids.Clear()
}

function Get-Sha256Safe([string]$Path) {
  try {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
  } catch {
    return $null
  }
}

function Get-PeInfo([string]$Path) {
  $obj = [ordered]@{
    path             = $Path
    exists           = $false
    length           = $null
    file_version     = $null
    product_version  = $null
    file_description = $null
    sha256           = $null
    error            = $null
  }
  try {
    if (-not (Test-Path -LiteralPath $Path)) {
      return [pscustomobject]$obj
    }
    $item = Get-Item -LiteralPath $Path
    $vi = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($Path)
    $obj.exists = $true
    $obj.length = [int64]$item.Length
    $obj.file_version = $vi.FileVersion
    $obj.product_version = $vi.ProductVersion
    $obj.file_description = $vi.FileDescription
    $obj.sha256 = Get-Sha256Safe $Path
  } catch {
    $obj.error = $_.Exception.Message
  }
  return [pscustomobject]$obj
}

function Get-DllInventoryNonRecursive([string]$Dir) {
  $result = [ordered]@{
    directory = $Dir
    exists    = $false
    files     = @()
    error     = $null
  }
  try {
    if (-not (Test-Path -LiteralPath $Dir)) {
      return [pscustomobject]$result
    }
    $result.exists = $true
    # Non-recursive: only this directory's files.
    $pattern = '^(torch_hip\.dll|c10_hip\.dll|amdhip64.*\.dll|amd_comgr.*\.dll|hipblas.*\.dll|rocblas.*\.dll|hsa.*\.dll)$'
    $files = Get-ChildItem -LiteralPath $Dir -File -ErrorAction SilentlyContinue |
      Where-Object { $_.Name -match $pattern }
    $list = @()
    foreach ($f in $files) {
      $list += ,(Get-PeInfo $f.FullName)
    }
    $result.files = $list
  } catch {
    $result.error = $_.Exception.Message
  }
  return [pscustomobject]$result
}

function Invoke-PythonImportOnly {
  param(
    [string]$PythonExe,
    [string]$ScriptPath,
    [int]$TimeoutSec
  )

  $result = [ordered]@{
    ok            = $false
    timed_out     = $false
    exit_code     = $null
    stdout        = ""
    stderr        = ""
    probe         = $null
    error         = $null
    child_pid     = $null
  }

  $stdoutPath = Join-Path $OutDir ("import_stdout_{0}.txt" -f [guid]::NewGuid().ToString("n"))
  $stderrPath = Join-Path $OutDir ("import_stderr_{0}.txt" -f [guid]::NewGuid().ToString("n"))

  try {
    $proc = Start-Process -FilePath $PythonExe -ArgumentList @($ScriptPath) `
      -PassThru -WindowStyle Hidden `
      -RedirectStandardOutput $stdoutPath `
      -RedirectStandardError $stderrPath
    $result.child_pid = $proc.Id
    Register-ChildPid $proc.Id

    $finished = $proc.WaitForExit($TimeoutSec * 1000)
    if (-not $finished) {
      $result.timed_out = $true
      $result.error = "import-only probe timed out after ${TimeoutSec}s"
      try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch { }
      try { $proc.WaitForExit(3000) | Out-Null } catch { }
    } else {
      $result.exit_code = $proc.ExitCode
    }

    if (Test-Path -LiteralPath $stdoutPath) {
      $result.stdout = [System.IO.File]::ReadAllText($stdoutPath)
    }
    if (Test-Path -LiteralPath $stderrPath) {
      $result.stderr = [System.IO.File]::ReadAllText($stderrPath)
    }

    $jsonText = ($result.stdout).Trim()
    if ($jsonText -notmatch '^\s*\{') {
      foreach ($line in (($result.stdout) -split "`r?`n")) {
        if ($line -match '^\s*\{') { $jsonText = $line.Trim() }
      }
    }
    if ($jsonText -match '^\s*\{') {
      try {
        $result.probe = $jsonText | ConvertFrom-Json
        $result.ok = [bool]$result.probe.ok
      } catch {
        $result.error = "JSON parse failed: " + $_.Exception.Message
      }
    } elseif (-not $result.error) {
      $result.error = "no JSON object in import-only stdout"
    }
  } catch {
    $result.error = $_.Exception.Message
  } finally {
    Remove-Item -LiteralPath $stdoutPath, $stderrPath -Force -ErrorAction SilentlyContinue
  }

  return [pscustomobject]$result
}

function Save-Reports([object]$ReportObj) {
  $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
  [System.IO.File]::WriteAllLines($reportTxt, $lines.ToArray(), $utf8NoBom)
  $jsonText = ($ReportObj | ConvertTo-Json -Depth 12)
  [System.IO.File]::WriteAllText($reportJson, $jsonText, $utf8NoBom)
  Write-Host "Wrote $reportTxt"
  Write-Host "Wrote $reportJson"
}

$report = [ordered]@{
  milestone     = "M2.2-pre / ROCm DLL diagnostic"
  generated_at  = (Get-Date).ToString("o")
  readonly      = $true
  timed_out     = $false
  confirmed_facts = @(
    "hipInfo.exe ran successfully with EXIT=0",
    "HIP enumerates only AMD Radeon RX 9070 XT",
    "HIP device index = 0",
    "iGPU and virtual displays are NOT in HIP compute device list",
    "torch.cuda initialization triggers 0xC0000005 ACCESS_VIOLATION",
    "M2.2 is paused; no LoRA / no GenerationService wiring"
  )
  checks        = [ordered]@{}
  conclusions   = [ordered]@{
    version_alignment = "evidence_insufficient"
    notes             = @()
  }
  script_errors = @()
}

$scriptExit = 0

try {
  Add-Line "=== DoroFill ROCm/PyTorch DLL Read-Only Diagnostic ==="
  Add-Line ("generated_at: " + $report.generated_at)
  Add-Line ("import_timeout_sec: " + $ImportTimeoutSec)
  Add-Line ("total_timeout_sec: " + $TotalTimeoutSec)
  Add-Line ("hang_fallback: disabled")
  Add-Line ""
  Add-Line "## Confirmed facts"
  foreach ($f in $report.confirmed_facts) { Add-Line ("- " + $f) }
  Add-Line ""

  # -------- A: Event log --------
  if (Test-BudgetRemaining) {
    Write-ProgressStep "[A/5] Event log"
    $checkA = [ordered]@{ ok = $false; events = @(); error = $null }
    try {
      $since = (Get-Date).AddHours(-24)
      $evts = @(Get-WinEvent -FilterHashtable @{
          LogName   = "Application"
          Id        = 1000, 1001
          StartTime = $since
        } -ErrorAction SilentlyContinue)

      $filtered = @()
      foreach ($e in $evts) {
        $msg = $e.Message
        if ($msg -match 'python\.exe|torch_hip\.dll|c10_hip\.dll|amdhip64|ROCm|AMD|torch|hip|roc') {
          $faultApp = $null; $faultMod = $null; $exCode = $null; $faultOff = $null; $reportId = $null; $bucket = $null
          if ($msg -match 'Faulting application name:\s*([^\r\n]+)') { $faultApp = $Matches[1].Trim() }
          if ($msg -match 'Faulting application path:\s*([^\r\n]+)') {
            if (-not $faultApp) { $faultApp = $Matches[1].Trim() }
          }
          if ($msg -match 'Faulting module name:\s*([^\r\n]+)') { $faultMod = $Matches[1].Trim() }
          if ($msg -match 'Exception code:\s*([^\r\n]+)') { $exCode = $Matches[1].Trim() }
          if ($msg -match 'Fault offset:\s*([^\r\n]+)') { $faultOff = $Matches[1].Trim() }
          if ($msg -match 'Report Id:\s*([^\r\n]+)') { $reportId = $Matches[1].Trim() }
          if ($msg -match 'Fault bucket[^\r\n]*:\s*([^\r\n]+)') { $bucket = $Matches[1].Trim() }
          $filtered += ,[pscustomobject]@{
            TimeCreated         = $e.TimeCreated.ToString("o")
            Id                  = $e.Id
            LevelDisplayName    = $e.LevelDisplayName
            FaultingApplication = $faultApp
            FaultingModule      = $faultMod
            ExceptionCode       = $exCode
            FaultOffset         = $faultOff
            ReportId            = $reportId
            FaultBucket         = $bucket
            Message             = $msg
          }
        }
      }
      $checkA.events = $filtered
      $checkA.ok = $true
    } catch {
      $checkA.error = $_.Exception.Message
      $report.script_errors += ("CheckA: " + $_.Exception.Message)
    } finally {
      $report.checks.event_log = [pscustomobject]$checkA
      Add-Line "## Check A: Application events 1000/1001 (last 24h, filtered)"
      if ($checkA.error) { Add-Line ("ERROR: " + $checkA.error) }
      Add-Line ("event_count: " + @($checkA.events).Count)
      foreach ($ev in $checkA.events) {
        Add-Line ("--- event Id=" + $ev.Id + " Time=" + $ev.TimeCreated)
        Add-Line ("FaultingApplication: " + $ev.FaultingApplication)
        Add-Line ("FaultingModule: " + $ev.FaultingModule)
        Add-Line ("ExceptionCode: " + $ev.ExceptionCode)
        Add-Line ("FaultOffset: " + $ev.FaultOffset)
        Add-Line ("ReportId: " + $ev.ReportId)
        Add-Line ("FaultBucket: " + $ev.FaultBucket)
        Add-Line "Message:"
        Add-Line $ev.Message
        Add-Line ""
      }
      Add-Line ""
    }
  } else {
    Write-ProgressStep "[A/5] SKIPPED (total timeout)"
    $report.checks.event_log = [pscustomobject]@{ ok = $false; skipped = $true; reason = "total_timeout" }
  }

  # -------- B: DLL inventory (fixed dirs only, non-recursive) --------
  if (Test-BudgetRemaining) {
    Write-ProgressStep "[B/5] DLL inventory"
    $scanDirs = @(
      "D:\app\envs\llm-rocm\Lib\site-packages\torch\lib",
      "C:\Program Files\AMD\ROCm\7.1\bin",
      "C:\Program Files\AMD\ROCm\7.1\lib",
      "C:\Windows\System32"
    )
    $inventories = @()
    try {
      Add-Line "## Check B: DLL inventory (non-recursive fixed dirs only)"
      foreach ($d in $scanDirs) {
        if (-not (Test-BudgetRemaining)) { break }
        $inv = Get-DllInventoryNonRecursive $d
        $inventories += ,$inv
        Add-Line ("### " + $d)
        Add-Line ("exists=" + $inv.exists + " error=" + $inv.error)
        foreach ($file in $inv.files) {
          Add-Line ("- " + $file.path)
          Add-Line ("  length=" + $file.length + " FileVersion=" + $file.file_version + " ProductVersion=" + $file.product_version)
          Add-Line ("  sha256=" + $file.sha256)
        }
        if (-not $inv.exists) { Add-Line "  (directory missing)" }
        elseif (@($inv.files).Count -eq 0) { Add-Line "  (no matching DLLs)" }
        Add-Line ""
      }
    } catch {
      $report.script_errors += ("CheckB: " + $_.Exception.Message)
      Add-Line ("Check B ERROR: " + $_.Exception.Message)
    } finally {
      $report.checks.dll_inventory = $inventories
    }
  } else {
    Write-ProgressStep "[B/5] SKIPPED (total timeout)"
    $report.checks.dll_inventory = @()
  }

  # -------- C: PATH --------
  if (Test-BudgetRemaining) {
    Write-ProgressStep "[C/5] PATH"
    $checkC = [ordered]@{
      ok           = $false
      path_entries = @()
      where        = [ordered]@{}
      error        = $null
      note         = "where.exe is PATH visibility clue only, NOT proof of actual load"
    }
    try {
      $idx = 0
      $entries = @()
      foreach ($raw in ($env:PATH -split ";")) {
        $p = $raw.Trim()
        if (-not $p) { $idx++; continue }
        $tags = @()
        if ($p -match '(?i)\\AMD\\ROCm\\7\.1') { $tags += "ROCm_7.1" }
        elseif ($p -match '(?i)\\AMD\\ROCm\\') { $tags += "other_ROCm" }
        if ($p -match '(?i)llm-rocm.*\\torch\\lib') { $tags += "torch_lib" }
        elseif ($p -match '(?i)llm-rocm') { $tags += "llm-rocm" }
        if ($p -match '(?i)\\AMD\\' -and ($tags -notcontains "ROCm_7.1") -and ($tags -notcontains "other_ROCm")) {
          $tags += "other_AMD"
        }
        $entries += ,[pscustomobject]@{ index = $idx; path = $p; tags = $tags }
        $idx++
      }
      $checkC.path_entries = $entries

      foreach ($name in @("amdhip64.dll", "torch_hip.dll", "c10_hip.dll", "hipInfo.exe")) {
        try {
          $found = @(& where.exe $name 2>$null)
          if ($LASTEXITCODE -ne 0) { $found = @() }
          $checkC.where[$name] = @($found)
        } catch {
          $checkC.where[$name] = @("error:" + $_.Exception.Message)
        }
      }
      $checkC.ok = $true
    } catch {
      $checkC.error = $_.Exception.Message
      $report.script_errors += ("CheckC: " + $_.Exception.Message)
    } finally {
      $report.checks.path = [pscustomobject]$checkC
      Add-Line "## Check C: PATH order (read-only)"
      Add-Line $checkC.note
      if ($checkC.error) { Add-Line ("ERROR: " + $checkC.error) }
      foreach ($e in $checkC.path_entries) {
        $tagText = if (@($e.tags).Count) { "  tags=[" + ($e.tags -join ",") + "]" } else { "" }
        Add-Line ("{0,3}: {1}{2}" -f $e.index, $e.path, $tagText)
      }
      Add-Line "where.exe clues:"
      foreach ($k in $checkC.where.Keys) {
        $vals = $checkC.where[$k]
        if (-not $vals -or @($vals).Count -eq 0) {
          Add-Line ("  " + $k + ": (not found on PATH)")
        } else {
          foreach ($v in $vals) { Add-Line ("  " + $k + ": " + $v) }
        }
      }
      Add-Line ""
    }
  } else {
    Write-ProgressStep "[C/5] SKIPPED (total timeout)"
    $report.checks.path = [pscustomobject]@{ ok = $false; skipped = $true; reason = "total_timeout" }
  }

  # -------- D: Import-only (timeout, NO hang fallback) --------
  if (Test-BudgetRemaining) {
    Write-ProgressStep "[D/5] Import-only modules"
    $checkD = [ordered]@{
      ok                   = $false
      import_probe         = $null
      loaded_at_import     = @()
      loaded_modules_method = $null
      hang_fallback        = "disabled"
      not_triggered_note   = "Device-init-time DLLs (e.g. amdhip64) may load only on torch.cuda.*; this run did NOT trigger that."
      timed_out            = $false
      error                = $null
    }
    try {
      if (-not (Test-Path -LiteralPath $Python)) { throw "Python not found: $Python" }
      if (-not (Test-Path -LiteralPath $ImportProbe)) { throw "Import probe not found: $ImportProbe" }

      $remaining = [math]::Max(1, [int]($TotalTimeoutSec - ((Get-Date) - $script:StartedAt).TotalSeconds))
      $timeoutUse = [math]::Min($ImportTimeoutSec, $remaining)
      Write-Host ("  import-only timeout={0}s" -f $timeoutUse)

      $importResult = Invoke-PythonImportOnly -PythonExe $Python -ScriptPath $ImportProbe -TimeoutSec $timeoutUse
      $checkD.timed_out = [bool]$importResult.timed_out
      $checkD.import_probe = $importResult.probe
      $checkD.error = $importResult.error

      if ($importResult.probe) {
        $method = [string]$importResult.probe.loaded_modules_method
        $checkD.loaded_modules_method = $method
        if ($method -eq "psutil.memory_maps") {
          $checkD.loaded_at_import = @($importResult.probe.loaded_related_modules)
          $checkD.ok = $true
        } elseif ($method -like "psutil_unavailable*" -or $method -like "psutil_memory_maps_failed*") {
          $checkD.loaded_at_import = @()
          $checkD.loaded_modules_method = "module enumeration skipped: psutil unavailable"
          $checkD.ok = $true
          if (-not $checkD.error) {
            $checkD.error = $null
          }
          Add-Line "NOTE: module enumeration skipped: psutil unavailable (hang fallback disabled)"
        } else {
          $checkD.loaded_at_import = @($importResult.probe.loaded_related_modules)
          $checkD.ok = [bool]$importResult.ok
        }
      }

      if ($importResult.timed_out) {
        $checkD.ok = $false
        $report.script_errors += "CheckD: import-only timed out; child killed"
      }
    } catch {
      $checkD.error = $_.Exception.Message
      $report.script_errors += ("CheckD: " + $_.Exception.Message)
    } finally {
      Stop-TrackedChildren
      $report.checks.loaded_modules = [pscustomobject]$checkD
      Add-Line "## Check D: import-only loaded modules"
      Add-Line $checkD.not_triggered_note
      Add-Line ("hang_fallback: " + $checkD.hang_fallback)
      Add-Line ("timed_out: " + $checkD.timed_out)
      if ($checkD.error) { Add-Line ("ERROR: " + $checkD.error) }
      Add-Line ("method: " + $checkD.loaded_modules_method)
      if ($checkD.import_probe) {
        Add-Line ("torch_version: " + $checkD.import_probe.torch_version)
        Add-Line ("torch_version_hip: " + $checkD.import_probe.torch_version_hip)
        Add-Line ("torch_file: " + $checkD.import_probe.torch_file)
        Add-Line ("import_probe_pid: " + $checkD.import_probe.pid)
      }
      Add-Line "loaded_at_import:"
      if (-not $checkD.loaded_at_import -or @($checkD.loaded_at_import).Count -eq 0) {
        Add-Line "  (none / skipped)"
      } else {
        foreach ($m in $checkD.loaded_at_import) { Add-Line ("  " + $m) }
      }
      Add-Line "NOT triggered this run: torch.cuda.* / HIP device initialization"
      Add-Line ""
    }
  } else {
    Write-ProgressStep "[D/5] SKIPPED (total timeout)"
    $report.checks.loaded_modules = [pscustomobject]@{ ok = $false; skipped = $true; reason = "total_timeout"; hang_fallback = "disabled" }
  }

  # -------- E: versions --------
  if (Test-BudgetRemaining) {
    Write-ProgressStep "[E/5] Version summary"
    $checkE = [ordered]@{
      ok                 = $false
      gpus               = @()
      hipinfo            = $null
      torch              = $null
      version_alignment  = "evidence_insufficient"
      alignment_notes    = @()
      error              = $null
    }
    try {
      $gpus = @()
      Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '9070|Radeon' } |
        ForEach-Object {
          $gpus += ,[pscustomobject]@{
            Name          = $_.Name
            DriverVersion = $_.DriverVersion
            DriverDate    = if ($_.DriverDate) { $_.DriverDate.ToString("o") } else { $null }
          }
        }
      $checkE.gpus = $gpus
      $checkE.hipinfo = Get-PeInfo "C:\Program Files\AMD\ROCm\7.1\bin\hipInfo.exe"

      $torchInfo = [ordered]@{ version = $null; hip = $null; file = $null }
      $probe = $null
      if ($report.checks.loaded_modules -and $report.checks.loaded_modules.import_probe) {
        $probe = $report.checks.loaded_modules.import_probe
        $torchInfo.version = $probe.torch_version
        $torchInfo.hip = $probe.torch_version_hip
        $torchInfo.file = $probe.torch_file
      }
      $checkE.torch = [pscustomobject]$torchInfo

      $notes = @()
      $hipStr = [string]$torchInfo.hip
      $hasTorchHip72 = $hipStr -match '7\.2'
      $pathHas71 = $false
      if ($report.checks.path -and $report.checks.path.path_entries) {
        foreach ($e in $report.checks.path.path_entries) {
          if ($e.tags -contains "ROCm_7.1") { $pathHas71 = $true }
        }
      }
      $amdhipInTorchLib = $false
      $amdhipInRoCm71 = $false
      if ($report.checks.dll_inventory) {
        foreach ($inv in $report.checks.dll_inventory) {
          foreach ($file in $inv.files) {
            if ($file.exists -and ($file.path -match 'amdhip64')) {
              if ($file.path -match '(?i)\\torch\\lib\\') { $amdhipInTorchLib = $true }
              if ($file.path -match '(?i)\\AMD\\ROCm\\7\.1\\') { $amdhipInRoCm71 = $true }
            }
          }
        }
      }

      if ($hasTorchHip72 -and ($pathHas71 -or $amdhipInRoCm71) -and (-not $amdhipInTorchLib)) {
        $checkE.version_alignment = "mix_risk"
        $notes += "torch reports HIP/ROCm 7.2.x; system ROCm 7.1 present on PATH or disk; amdhip64 not found inside torch\lib"
      } elseif ($hasTorchHip72 -and $amdhipInTorchLib -and -not $pathHas71) {
        $checkE.version_alignment = "consistent"
        $notes += "torch HIP 7.2.x with amdhip64 inside torch\lib and no ROCm 7.1 PATH tag observed"
      } else {
        $checkE.version_alignment = "evidence_insufficient"
        $notes += "insufficient evidence for consistency vs mix; import-only may not load amdhip64"
      }
      $checkE.alignment_notes = $notes
      $checkE.ok = $true
    } catch {
      $checkE.error = $_.Exception.Message
      $report.script_errors += ("CheckE: " + $_.Exception.Message)
    } finally {
      $report.checks.versions = [pscustomobject]$checkE
      $report.conclusions.version_alignment = $checkE.version_alignment
      $report.conclusions.notes = @($checkE.alignment_notes)
      Add-Line "## Check E: driver / HIP / torch versions"
      if ($checkE.error) { Add-Line ("ERROR: " + $checkE.error) }
      foreach ($g in $checkE.gpus) {
        Add-Line ("GPU: " + $g.Name + " DriverVersion=" + $g.DriverVersion + " DriverDate=" + $g.DriverDate)
      }
      if ($checkE.hipinfo) {
        Add-Line ("hipInfo path: " + $checkE.hipinfo.path)
        Add-Line ("hipInfo exists=" + $checkE.hipinfo.exists + " FileVersion=" + $checkE.hipinfo.file_version + " ProductVersion=" + $checkE.hipinfo.product_version)
      }
      if ($checkE.torch) {
        Add-Line ("torch version: " + $checkE.torch.version)
        Add-Line ("torch.version.hip: " + $checkE.torch.hip)
      }
      Add-Line ("version_alignment: " + $checkE.version_alignment)
      foreach ($n in $checkE.alignment_notes) { Add-Line ("- " + $n) }
      Add-Line "NOTE: alignment is a risk label only; no upgrade/downgrade performed."
      Add-Line ""
    }
  } else {
    Write-ProgressStep "[E/5] SKIPPED (total timeout)"
    $report.checks.versions = [pscustomobject]@{ ok = $false; skipped = $true; reason = "total_timeout" }
  }

  if ($script:TimedOut) {
    $report.timed_out = $true
    Add-Line "TOTAL TIMEOUT reached; partial report written."
    Write-Host "TOTAL TIMEOUT reached; writing partial report."
  }

  Add-Line "## Script errors (isolated)"
  if (-not $report.script_errors -or @($report.script_errors).Count -eq 0) {
    Add-Line "(none)"
  } else {
    foreach ($err in $report.script_errors) { Add-Line ("- " + $err) }
  }
  Add-Line ""
  Add-Line "=== END ==="

  try {
    Save-Reports -ReportObj $report
  } catch {
    Write-Host ("Failed to write reports: " + $_.Exception.Message)
    $scriptExit = 1
  }
}
catch {
  Write-Host ("FATAL: " + $_.Exception.Message)
  $report.script_errors += ("FATAL: " + $_.Exception.Message)
  Add-Line ("FATAL: " + $_.Exception.Message)
  try { Save-Reports -ReportObj $report } catch { $scriptExit = 1 }
  $scriptExit = 1
}
finally {
  Stop-TrackedChildren
  # Extra sweep: kill any python still running our import probe command line if possible.
  try {
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue |
      Where-Object { $_.CommandLine -and ($_.CommandLine -match 'm22_import_only_modules\.py') } |
      ForEach-Object {
        try { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue } catch { }
      }
  } catch { }
}

exit $scriptExit
