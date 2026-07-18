# Read-only pip / ROCm provenance audit for llm-rocm.
# Uses python -m pip only. Never imports torch. Never repairs packages.
# Safe to delete after use.
param(
  [string]$Python = "D:\app\envs\llm-rocm\Scripts\python.exe",
  [string]$RepoRoot = "",
  [string]$OutDir = ""
)

$ErrorActionPreference = "Continue"

if (-not $RepoRoot) {
  $RepoRoot = Split-Path -Parent $PSScriptRoot
}
if (-not $OutDir) {
  $OutDir = Join-Path $RepoRoot "logs\m22_pip_rocm_provenance"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$reportTxt = Join-Path $OutDir "report.txt"
$reportJson = Join-Path $OutDir "report.json"
$sitePackages = "D:\app\envs\llm-rocm\Lib\site-packages"
$sdkCoreDir = Join-Path $sitePackages "_rocm_sdk_core"
$amdHipDll = Join-Path $sdkCoreDir "bin\amdhip64_7.dll"

$lines = New-Object System.Collections.Generic.List[string]
function Add-Line([string]$Text) { $script:lines.Add($Text) | Out-Null }
function Write-Step([string]$Msg) {
  $stamp = (Get-Date).ToString("HH:mm:ss")
  Write-Host ("[{0}] {1}" -f $stamp, $Msg)
  Add-Line ("[{0}] {1}" -f $stamp, $Msg)
}

function Invoke-PyPip {
  param([string[]]$PipArgs)
  $stdoutPath = Join-Path $OutDir ("pip_stdout_{0}.txt" -f [guid]::NewGuid().ToString("n"))
  $stderrPath = Join-Path $OutDir ("pip_stderr_{0}.txt" -f [guid]::NewGuid().ToString("n"))
  $result = [ordered]@{
    ok        = $false
    exit_code = $null
    stdout    = ""
    stderr    = ""
    error     = $null
  }
  try {
    $argList = @("-m", "pip") + $PipArgs
    $p = Start-Process -FilePath $Python -ArgumentList $argList `
      -PassThru -WindowStyle Hidden `
      -RedirectStandardOutput $stdoutPath `
      -RedirectStandardError $stderrPath
    $finished = $p.WaitForExit(60000)
    if (-not $finished) {
      try { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } catch { }
      $result.error = "pip command timed out after 60s"
    } else {
      $result.exit_code = $p.ExitCode
      $result.ok = ($p.ExitCode -eq 0)
    }
    if (Test-Path $stdoutPath) { $result.stdout = [System.IO.File]::ReadAllText($stdoutPath) }
    if (Test-Path $stderrPath) { $result.stderr = [System.IO.File]::ReadAllText($stderrPath) }
  } catch {
    $result.error = $_.Exception.Message
  } finally {
    Remove-Item -LiteralPath $stdoutPath, $stderrPath -Force -ErrorAction SilentlyContinue
  }
  return [pscustomobject]$result
}

function Get-FileSha256([string]$Path) {
  try { return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
  catch { return $null }
}

function Get-FileMeta([string]$Path) {
  $obj = [ordered]@{
    path             = $Path
    exists           = $false
    length           = $null
    file_version     = $null
    product_version  = $null
    creation_time    = $null
    last_write_time  = $null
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
    $obj.creation_time = $item.CreationTime.ToString("o")
    $obj.last_write_time = $item.LastWriteTime.ToString("o")
    $obj.sha256 = Get-FileSha256 $Path
  } catch {
    $obj.error = $_.Exception.Message
  }
  return [pscustomobject]$obj
}

function Parse-PipShow([string]$Text) {
  $map = [ordered]@{}
  foreach ($line in ($Text -split "`r?`n")) {
    if ($line -match '^([^:]+):\s*(.*)$') {
      $map[$Matches[1].Trim()] = $Matches[2].Trim()
    }
  }
  return $map
}

function Get-DistNameFromDistInfoDir([string]$DirName) {
  # e.g. torch-2.9.1+rocm7.2.1.dist-info -> torch
  if ($DirName -match '^(.*)-[0-9].*\.dist-info$') { return $Matches[1] }
  if ($DirName -match '^(.*)\.dist-info$') { return $Matches[1] }
  return $DirName
}

$report = [ordered]@{
  milestone    = "M2.2-pre / pip ROCm provenance"
  generated_at = (Get-Date).ToString("o")
  readonly     = $true
  python       = $Python
  site_packages = $sitePackages
  checks       = [ordered]@{}
  conclusion   = [ordered]@{
    version_alignment = "evidence_insufficient"
    evidence          = @()
  }
  script_errors = @()
}

Add-Line "=== DoroFill pip / ROCm provenance (read-only) ==="
Add-Line ("generated_at: " + $report.generated_at)
Add-Line ("python: " + $Python)
Add-Line ("site_packages: " + $sitePackages)
Add-Line "constraints: no import torch; no cuda; no PATH changes; no repairs"
Add-Line ""

# ---- 1) Python / pip version ----
Write-Step "[1/7] Python and pip --version"
$pipVer = [ordered]@{ ok = $false; stdout = ""; stderr = ""; error = $null }
try {
  if (-not (Test-Path -LiteralPath $Python)) { throw "Python not found: $Python" }
  $r = Invoke-PyPip -PipArgs @("--version")
  $pipVer.ok = $r.ok
  $pipVer.stdout = $r.stdout.Trim()
  $pipVer.stderr = $r.stderr.Trim()
  $pipVer.error = $r.error
  if (-not $r.ok -and $r.error) { $report.script_errors += ("pip --version: " + $r.error) }
} catch {
  $pipVer.error = $_.Exception.Message
  $report.script_errors += ("pip --version: " + $_.Exception.Message)
} finally {
  $report.checks.pip_version = [pscustomobject]$pipVer
  Add-Line "## pip --version"
  Add-Line ("stdout: " + $pipVer.stdout)
  if ($pipVer.stderr) { Add-Line ("stderr: " + $pipVer.stderr) }
  if ($pipVer.error) { Add-Line ("error: " + $pipVer.error) }
  Add-Line ""
}

# ---- 2) Discover related dist-info ----
Write-Step "[2/7] Discover related *.dist-info"
$distInfos = @()
try {
  $dirs = Get-ChildItem -LiteralPath $sitePackages -Directory -Filter "*.dist-info" -ErrorAction Stop |
    Where-Object { $_.Name -match 'torch|rocm|hip|amd|miopen|rocblas' }
  foreach ($d in $dirs) {
    $distName = Get-DistNameFromDistInfoDir $d.Name
    # Normalize: pip distribution names often use dashes; folder may use underscores.
    $pipName = $distName -replace '_', '-'
    $distInfos += ,[pscustomobject]@{
      dist_info_dir     = $d.FullName
      dist_info_name    = $d.Name
      guessed_dist_name = $distName
      pip_show_name     = $pipName
      creation_time     = $d.CreationTime.ToString("o")
      last_write_time   = $d.LastWriteTime.ToString("o")
    }
  }
} catch {
  $report.script_errors += ("discover dist-info: " + $_.Exception.Message)
}
$report.checks.dist_info_discovered = $distInfos
Add-Line "## Discovered related dist-info"
if (@($distInfos).Count -eq 0) {
  Add-Line "(none matched keywords)"
} else {
  foreach ($d in $distInfos) {
    Add-Line ("- " + $d.dist_info_name + " pip_show_name=" + $d.pip_show_name)
    Add-Line ("  path=" + $d.dist_info_dir)
    Add-Line ("  created=" + $d.creation_time + " modified=" + $d.last_write_time)
  }
}
Add-Line ""

# ---- 3) pip show for each discovered package (+ ensure torch) ----
Write-Step "[3/7] pip show for discovered distributions"
$showResults = @()
$namesToShow = New-Object System.Collections.Generic.List[string]
foreach ($d in $distInfos) {
  if (-not $namesToShow.Contains($d.pip_show_name)) { $namesToShow.Add($d.pip_show_name) | Out-Null }
  # Also try underscore form if different
  $alt = $d.guessed_dist_name
  if ($alt -ne $d.pip_show_name -and -not $namesToShow.Contains($alt)) {
    $namesToShow.Add($alt) | Out-Null
  }
}
if (-not $namesToShow.Contains("torch")) { $namesToShow.Insert(0, "torch") | Out-Null }

foreach ($name in $namesToShow) {
  $item = [ordered]@{
    name      = $name
    ok        = $false
    exit_code = $null
    fields    = [ordered]@{}
    raw       = ""
    stderr    = ""
    error     = $null
  }
  try {
    $r = Invoke-PyPip -PipArgs @("show", $name)
    $item.exit_code = $r.exit_code
    $item.raw = $r.stdout
    $item.stderr = $r.stderr
    $item.error = $r.error
    if ($r.stdout -and $r.stdout.Trim().Length -gt 0 -and $r.exit_code -eq 0) {
      $item.fields = Parse-PipShow $r.stdout
      $item.ok = $true
    } else {
      $item.ok = $false
      # Do not abort whole script on missing/guess name.
    }
  } catch {
    $item.error = $_.Exception.Message
  }
  $showResults += ,[pscustomobject]$item
  Add-Line ("### pip show " + $name)
  if ($item.ok) {
    foreach ($k in @("Name","Version","Summary","Home-page","Author","License","Location","Requires","Required-by")) {
      if ($item.fields.Contains($k)) { Add-Line ($k + ": " + $item.fields[$k]) }
    }
  } else {
    Add-Line ("ok=false exit=" + $item.exit_code + " error=" + $item.error)
    if ($item.stderr) { Add-Line ("stderr: " + $item.stderr.Trim()) }
  }
  Add-Line ""
}
$report.checks.pip_show = $showResults

# ---- 4) pip freeze related lines ----
Write-Step "[4/7] pip freeze (filtered)"
$freeze = [ordered]@{ ok = $false; related_lines = @(); error = $null; raw_exit = $null }
try {
  $r = Invoke-PyPip -PipArgs @("freeze")
  $freeze.raw_exit = $r.exit_code
  $freeze.error = $r.error
  if ($r.stdout) {
    $related = @()
    foreach ($line in ($r.stdout -split "`r?`n")) {
      if ($line -match '(?i)torch|rocm|hip|amd|miopen|rocblas') {
        $related += $line.Trim()
      }
    }
    $freeze.related_lines = $related
    $freeze.ok = ($r.exit_code -eq 0)
  }
} catch {
  $freeze.error = $_.Exception.Message
  $report.script_errors += ("pip freeze: " + $_.Exception.Message)
}
$report.checks.pip_freeze_related = [pscustomobject]$freeze
Add-Line "## pip freeze related lines"
if ($freeze.error) { Add-Line ("error: " + $freeze.error) }
if (@($freeze.related_lines).Count -eq 0) {
  Add-Line "(none)"
} else {
  foreach ($l in $freeze.related_lines) { Add-Line $l }
}
Add-Line ""

# ---- 5) METADATA / WHEEL / INSTALLER / direct_url.json ----
Write-Step "[5/7] Read dist-info metadata files"
$metaReports = @()
foreach ($d in $distInfos) {
  $entry = [ordered]@{
    dist_info_name = $d.dist_info_name
    dist_info_dir  = $d.dist_info_dir
    metadata       = [ordered]@{}
    metadata_requires_dist = @()
    wheel          = $null
    installer      = $null
    direct_url     = $null
    errors         = @()
  }
  try {
    $metaPath = Join-Path $d.dist_info_dir "METADATA"
    if (Test-Path -LiteralPath $metaPath) {
      $metaText = Get-Content -LiteralPath $metaPath -Raw -ErrorAction Stop
      $requires = @()
      foreach ($line in ($metaText -split "`r?`n")) {
        if ($line -match '^(Name|Version|Summary|Home-page|Download-URL|Requires-Python):\s*(.*)$') {
          $entry.metadata[$Matches[1]] = $Matches[2].Trim()
        }
        if ($line -match '^Requires-Dist:\s*(.*)$') {
          $requires += $Matches[1].Trim()
        }
      }
      $entry.metadata_requires_dist = $requires
    } else {
      $entry.errors += "METADATA missing"
    }

    foreach ($fname in @("WHEEL", "INSTALLER", "direct_url.json")) {
      $p = Join-Path $d.dist_info_dir $fname
      if (Test-Path -LiteralPath $p) {
        try {
          $content = Get-Content -LiteralPath $p -Raw -ErrorAction Stop
          if ($fname -eq "WHEEL") { $entry.wheel = $content.TrimEnd() }
          elseif ($fname -eq "INSTALLER") { $entry.installer = $content.TrimEnd() }
          elseif ($fname -eq "direct_url.json") { $entry.direct_url = $content.TrimEnd() }
        } catch {
          $entry.errors += ($fname + ": " + $_.Exception.Message)
        }
      }
    }
  } catch {
    $entry.errors += $_.Exception.Message
  }
  $metaReports += ,[pscustomobject]$entry

  Add-Line ("### METADATA bundle: " + $d.dist_info_name)
  foreach ($k in $entry.metadata.Keys) { Add-Line ($k + ": " + $entry.metadata[$k]) }
  Add-Line "Requires-Dist:"
  if (@($entry.metadata_requires_dist).Count -eq 0) { Add-Line "  (none)" }
  else { foreach ($rd in $entry.metadata_requires_dist) { Add-Line ("  " + $rd) } }
  Add-Line ("INSTALLER: " + $entry.installer)
  Add-Line "WHEEL:"
  Add-Line $(if ($entry.wheel) { $entry.wheel } else { "(missing)" })
  Add-Line "direct_url.json:"
  Add-Line $(if ($entry.direct_url) { $entry.direct_url } else { "(missing)" })
  if (@($entry.errors).Count) {
    Add-Line "errors:"
    foreach ($e in $entry.errors) { Add-Line ("  " + $e) }
  }
  Add-Line ""
}
$report.checks.dist_info_files = $metaReports

# ---- 6) Map _rocm_sdk_core to distribution via RECORD ----
Write-Step "[6/7] Map _rocm_sdk_core via RECORD"
$sdkMap = [ordered]@{
  directory_exists = (Test-Path -LiteralPath $sdkCoreDir)
  directory        = $sdkCoreDir
  owning_dist_infos = @()
  record_hits       = @()
  error             = $null
}
try {
  $hits = @()
  $owners = New-Object System.Collections.Generic.List[string]
  $allDist = Get-ChildItem -LiteralPath $sitePackages -Directory -Filter "*.dist-info" -ErrorAction SilentlyContinue
  foreach ($d in $allDist) {
    $recordPath = Join-Path $d.FullName "RECORD"
    if (-not (Test-Path -LiteralPath $recordPath)) { continue }
    try {
      $recLines = Get-Content -LiteralPath $recordPath -ErrorAction Stop
      $matched = @($recLines | Where-Object { $_ -match '_rocm_sdk_core' })
      if ($matched.Count -gt 0) {
        if (-not $owners.Contains($d.Name)) { $owners.Add($d.Name) | Out-Null }
        foreach ($m in $matched) {
          # Keep a bounded sample
          if (@($hits).Count -lt 80) {
            $hits += ,[pscustomobject]@{ dist_info = $d.Name; record_line = $m }
          }
        }
      }
    } catch {
      # continue other RECORD files
    }
  }
  $sdkMap.owning_dist_infos = @($owners)
  $sdkMap.record_hits = $hits
} catch {
  $sdkMap.error = $_.Exception.Message
  $report.script_errors += ("RECORD map: " + $_.Exception.Message)
}
$report.checks.rocm_sdk_core_mapping = [pscustomobject]$sdkMap
Add-Line "## _rocm_sdk_core ownership via RECORD"
Add-Line ("directory_exists=" + $sdkMap.directory_exists + " path=" + $sdkMap.directory)
Add-Line ("owning_dist_infos: " + (($sdkMap.owning_dist_infos) -join ", "))
Add-Line ("record_hit_sample_count: " + @($sdkMap.record_hits).Count)
foreach ($h in @($sdkMap.record_hits | Select-Object -First 30)) {
  Add-Line ("- [" + $h.dist_info + "] " + $h.record_line)
}
if ($sdkMap.error) { Add-Line ("error: " + $sdkMap.error) }
Add-Line ""

# ---- 7) amdhip64_7.dll file facts ----
Write-Step "[7/7] amdhip64_7.dll file facts"
$dllInfo = Get-FileMeta $amdHipDll
$report.checks.amdhip64_7 = $dllInfo
Add-Line "## amdhip64_7.dll"
Add-Line ("path: " + $dllInfo.path)
Add-Line ("exists: " + $dllInfo.exists)
Add-Line ("length: " + $dllInfo.length)
Add-Line ("FileVersion: " + $dllInfo.file_version)
Add-Line ("ProductVersion: " + $dllInfo.product_version)
Add-Line ("CreationTime: " + $dllInfo.creation_time)
Add-Line ("LastWriteTime: " + $dllInfo.last_write_time)
Add-Line ("SHA256: " + $dllInfo.sha256)
if ($dllInfo.error) { Add-Line ("error: " + $dllInfo.error) }
Add-Line ""

# ---- Conclusion (labels only, no repairs) ----
Write-Step "Conclusion (label only)"
$evidence = New-Object System.Collections.Generic.List[string]
$alignment = "evidence_insufficient"
$runtimeRisk = "high"

try {
  $torchShow = $showResults | Where-Object { $_.name -eq "torch" -and $_.ok } | Select-Object -First 1
  $torchVer = $null
  if ($torchShow -and $torchShow.fields.Contains("Version")) {
    $torchVer = [string]$torchShow.fields["Version"]
    $evidence.Add("torch pip Version=" + $torchVer) | Out-Null
  } else {
    $evidence.Add("torch pip metadata was not successfully extracted in this run") | Out-Null
  }

  $owners = @($sdkMap.owning_dist_infos)
  if ($owners.Count -ge 1) {
    $evidence.Add("RECORD maps _rocm_sdk_core to: " + ($owners -join ", ")) | Out-Null
  } else {
    $evidence.Add("RECORD mapping for _rocm_sdk_core not found") | Out-Null
  }

  if ($dllInfo.exists) {
    $evidence.Add(("env amdhip64_7.dll FileVersion=" + $dllInfo.file_version + " ProductVersion=" + $dllInfo.product_version)) | Out-Null
    $evidence.Add("prior crash faulting module was env _rocm_sdk_core\bin\amdhip64_7.dll") | Out-Null
  }

  $evidence.Add("system ROCm 7.1 and env rocm_sdk_core 7.2.1 are separate distribution channels") | Out-Null
  $evidence.Add("FileVersion difference vs system ROCm 7.1 amdhip64_7.dll alone does NOT imply install mix_risk") | Out-Null
  $evidence.Add("system hipInfo on ROCm 7.1 works; env torch import hangs/crashes in bundled HIP") | Out-Null
  $evidence.Add("runtime_compatibility_risk=high for rocm_sdk_core 7.2.1 / amdhip64_7.dll 10.0.3581.0 vs current driver/device") | Out-Null

  # version_alignment stays evidence_insufficient unless torch pip metadata proves same-batch consistency
  $alignment = "evidence_insufficient"
} catch {
  $evidence.Add("conclusion error: " + $_.Exception.Message) | Out-Null
  $alignment = "evidence_insufficient"
  $runtimeRisk = "high"
}

$report.conclusion.version_alignment = $alignment
$report.conclusion.runtime_compatibility_risk = $runtimeRisk
$report.conclusion.evidence = @($evidence)

Add-Line "## Conclusion"
Add-Line ("version_alignment: " + $alignment)
Add-Line ("runtime_compatibility_risk: " + $runtimeRisk)
Add-Line "evidence:"
foreach ($e in $evidence) { Add-Line ("- " + $e) }
Add-Line "NOTE: labels only; no upgrade/downgrade/reinstall/PATH/DLL actions performed."
Add-Line ""
Add-Line "## Script errors"
if (@($report.script_errors).Count -eq 0) { Add-Line "(none)" }
else { foreach ($e in $report.script_errors) { Add-Line ("- " + $e) } }
Add-Line ""
Add-Line "=== END ==="

# Always write reports, then force-process exit (avoid ConvertTo-Json hang / leftover hosts).
$utf8 = New-Object System.Text.UTF8Encoding($false)
$writeOk = $true
try {
  [System.IO.File]::WriteAllLines($reportTxt, $lines.ToArray(), $utf8)
  Write-Host "Wrote $reportTxt"
} catch {
  Write-Host ("Failed writing report.txt: " + $_.Exception.Message)
  $writeOk = $false
}

try {
  # Shallow JSON to avoid deep-graph / circular serialization CPU spin.
  $jsonObj = [ordered]@{
    milestone     = $report.milestone
    generated_at  = $report.generated_at
    python        = $report.python
    conclusion    = $report.conclusion
    script_errors = $report.script_errors
    pip_version   = $report.checks.pip_version
    dist_info_discovered_names = @($distInfos | ForEach-Object { $_.dist_info_name })
    pip_show_ok_names = @($showResults | Where-Object { $_.ok } | ForEach-Object { $_.name })
    pip_freeze_related = $report.checks.pip_freeze_related
    rocm_sdk_core_mapping_owners = $sdkMap.owning_dist_infos
    amdhip64_7 = $dllInfo
    note = "Full textual detail is in report.txt; JSON is a shallow summary to ensure prompt exit."
  }
  [System.IO.File]::WriteAllText($reportJson, ($jsonObj | ConvertTo-Json -Depth 6 -Compress), $utf8)
  Write-Host "Wrote $reportJson"
} catch {
  Write-Host ("Failed writing report.json: " + $_.Exception.Message)
  $writeOk = $false
}

Get-Job -ErrorAction SilentlyContinue | Stop-Job -Force -ErrorAction SilentlyContinue
Get-Job -ErrorAction SilentlyContinue | Remove-Job -Force -ErrorAction SilentlyContinue
if ($writeOk) { [Environment]::Exit(0) } else { [Environment]::Exit(1) }
