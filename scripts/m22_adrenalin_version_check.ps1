# Read-only AMD Adrenalin public release version check.
# Does not import torch, change drivers, registry, or PATH. Safe to delete.
param(
  [string]$RepoRoot = "",
  [string]$OutDir = ""
)

$ErrorActionPreference = "Continue"

if (-not $RepoRoot) { $RepoRoot = Split-Path -Parent $PSScriptRoot }
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot "logs\m22_adrenalin_version_check" }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$reportTxt = Join-Path $OutDir "report.txt"
$reportJson = Join-Path $OutDir "report.json"
$lines = New-Object System.Collections.Generic.List[string]
function L([string]$t) { $script:lines.Add($t) | Out-Null }
function Step([string]$m) {
  Write-Host $m
  L $m
}

$report = [ordered]@{
  milestone = "M2.2-pre / Adrenalin release version check"
  generated_at = (Get-Date).ToString("o")
  readonly = $true
  wmi_video_driverversion_known = "32.0.23033.1002"
  target_adrenalin = "26.2.2"
  checks = [ordered]@{}
  judgment = [ordered]@{
    adrenalin_release = "evidence_insufficient"
    evidence = @()
  }
  next_env_plan_if_confirmed_26_2_2 = "A1: new venv from AMD official full ROCm 7.2.1 publish set"
  next_env_plan_if_a1_fails = "A2: new venv official older combo PyTorch 2.8 + ROCm 6.4.4"
  deferred = "Scheme B (keep torch 2.9.1, hand-swap runtime) deferred due to strict official binding"
}

L "=== AMD Adrenalin release version (read-only) ==="
L ("generated_at: " + $report.generated_at)
L "known_wmi_DriverVersion: 32.0.23033.1002 (insufficient alone to map public Adrenalin release)"
L "target: Adrenalin Edition 26.2.2 (AMD ROCm 7.2.1 Windows prerequisite)"
L "constraints: no torch; no driver changes; no uninstall; no registry writes; no M2.2"
L ""

# ---- 1) Installed programs / Uninstall keys (DisplayName + DisplayVersion) ----
Step "[1/4] Installed programs / Uninstall DisplayVersion"
$uninstallHits = @()
try {
  $roots = @(
    "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*",
    "HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*",
    "HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*"
  )
  foreach ($root in $roots) {
    Get-ItemProperty $root -ErrorAction SilentlyContinue |
      Where-Object {
        $_.DisplayName -and (
          $_.DisplayName -match 'Adrenalin|AMD Software|AMD Radeon|AMD Catalyst'
        )
      } |
      ForEach-Object {
        $uninstallHits += ,[pscustomobject]@{
          Hive           = $root
          DisplayName    = $_.DisplayName
          DisplayVersion = $_.DisplayVersion
          Publisher      = $_.Publisher
          InstallDate    = $_.InstallDate
          InstallLocation = $_.InstallLocation
        }
      }
  }
} catch {
  L ("ERROR: " + $_.Exception.Message)
}
$report.checks.uninstall_entries = $uninstallHits
L "## Uninstall / AMD Software entries"
if (@($uninstallHits).Count -eq 0) {
  L "(none matched)"
} else {
  foreach ($h in $uninstallHits) {
    L ("- DisplayName: " + $h.DisplayName)
    L ("  DisplayVersion: " + $h.DisplayVersion)
    L ("  Publisher: " + $h.Publisher)
    L ("  InstallDate: " + $h.InstallDate)
    L ("  InstallLocation: " + $h.InstallLocation)
  }
}
L ""

# ---- 2) Extra AMD Software registry DisplayVersion (CN / Install paths) ----
Step "[2/4] AMD Software registry DisplayVersion clues"
$regHits = @()
try {
  $regPaths = @(
    "HKLM:\SOFTWARE\AMD\CN",
    "HKLM:\SOFTWARE\AMD\AMDSoftware",
    "HKLM:\SOFTWARE\WOW6432Node\AMD\CN",
    "HKLM:\SOFTWARE\WOW6432Node\AMD\AMDSoftware"
  )
  foreach ($rp in $regPaths) {
    if (Test-Path -LiteralPath $rp) {
      try {
        $props = Get-ItemProperty -LiteralPath $rp -ErrorAction Stop
        $regHits += ,[pscustomobject]@{
          Path = $rp
          Properties = ($props.PSObject.Properties |
            Where-Object { $_.Name -notmatch '^PS' } |
            ForEach-Object { $_.Name + "=" + $_.Value }) -join "; "
        }
      } catch {
        $regHits += ,[pscustomobject]@{ Path = $rp; Properties = ("read_error=" + $_.Exception.Message) }
      }
    }
  }
} catch {
  L ("ERROR: " + $_.Exception.Message)
}
$report.checks.amd_registry = $regHits
L "## AMD registry keys (read-only)"
if (@($regHits).Count -eq 0) { L "(no standard AMD CN/AMDSoftware keys found)" }
else {
  foreach ($h in $regHits) {
    L ("- " + $h.Path)
    L ("  " + $h.Properties)
  }
}
L ""

# ---- 3) Win32_PnPSignedDriver for AMD display ----
Step "[3/4] Win32_PnPSignedDriver"
$pnp = @()
try {
  Get-CimInstance Win32_PnPSignedDriver -ErrorAction SilentlyContinue |
    Where-Object {
      $_.DeviceName -and (
        $_.DeviceName -match 'Radeon|AMD' -or
        $_.DriverProviderName -match 'Advanced Micro Devices|ATI'
      )
    } |
    Where-Object {
      $_.DeviceClass -eq 'DISPLAY' -or $_.InfName -match 'u0|u1|display|amdkmd' -or $_.DeviceName -match 'Radeon|9070|Graphics'
    } |
    ForEach-Object {
      $pnp += ,[pscustomobject]@{
        DeviceName         = $_.DeviceName
        DriverVersion      = $_.DriverVersion
        DriverDate         = if ($_.DriverDate) { $_.DriverDate.ToString("o") } else { $null }
        InfName            = $_.InfName
        DriverProviderName = $_.DriverProviderName
        DeviceClass        = $_.DeviceClass
        HardwareID         = ($_.HardwareID -join "; ")
      }
    }
} catch {
  L ("ERROR: " + $_.Exception.Message)
}
# Also always include video controllers WMI for cross-check
$video = @()
try {
  Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match 'Radeon|AMD|9070' } |
    ForEach-Object {
      $video += ,[pscustomobject]@{
        Name          = $_.Name
        DriverVersion = $_.DriverVersion
        DriverDate    = if ($_.DriverDate) { $_.DriverDate.ToString("o") } else { $null }
        PNPDeviceID   = $_.PNPDeviceID
      }
    }
} catch {}
$report.checks.pnp_signed_drivers = $pnp
$report.checks.video_controllers = $video
L "## Win32_PnPSignedDriver (AMD/Radeon filtered)"
if (@($pnp).Count -eq 0) { L "(none)" }
else {
  foreach ($d in $pnp) {
    L ("- DeviceName: " + $d.DeviceName)
    L ("  DriverVersion: " + $d.DriverVersion)
    L ("  DriverDate: " + $d.DriverDate)
    L ("  InfName: " + $d.InfName)
    L ("  DriverProviderName: " + $d.DriverProviderName)
  }
}
L "## Win32_VideoController cross-check"
foreach ($v in $video) {
  L ("- " + $v.Name + " DriverVersion=" + $v.DriverVersion + " DriverDate=" + $v.DriverDate)
}
L ""

# ---- 4) pnputil /enum-drivers (AMD INF) ----
Step "[4/4] pnputil /enum-drivers"
$pnpUtilText = ""
$pnpUtilParsed = @()
try {
  $pnpUtilText = (& pnputil.exe /enum-drivers 2>&1 | Out-String)
  # Parse blocks loosely: look for Published Name / Driver Version near AMD
  $blocks = $pnpUtilText -split "(?=Published Name:)"
  foreach ($b in $blocks) {
    if ($b -match '(?i)AMD|Radeon|amdkmd|atikmpag|u0.*amd') {
      $pub = $null; $orig = $null; $class = $null; $ver = $null; $date = $null; $prov = $null
      if ($b -match 'Published Name:\s*([^\r\n]+)') { $pub = $Matches[1].Trim() }
      if ($b -match 'Original Name:\s*([^\r\n]+)') { $orig = $Matches[1].Trim() }
      if ($b -match 'Class Name:\s*([^\r\n]+)') { $class = $Matches[1].Trim() }
      if ($b -match 'Driver Version:\s*([^\r\n]+)') { $ver = $Matches[1].Trim() }
      if ($b -match 'Driver Date:\s*([^\r\n]+)') { $date = $Matches[1].Trim() }
      if ($b -match 'Provider Name:\s*([^\r\n]+)') { $prov = $Matches[1].Trim() }
      if ($class -match 'Display|Extension' -or $orig -match '(?i)u0|u1|amdkmd|display' -or $prov -match 'Advanced Micro Devices') {
        $pnpUtilParsed += ,[pscustomobject]@{
          PublishedName = $pub
          OriginalName  = $orig
          ClassName     = $class
          DriverVersion = $ver
          DriverDate    = $date
          ProviderName  = $prov
        }
      }
    }
  }
} catch {
  L ("ERROR: " + $_.Exception.Message)
}
$report.checks.pnputil_amd_related = $pnpUtilParsed
# Keep raw truncated to avoid huge reports
$report.checks.pnputil_raw_length = $pnpUtilText.Length
L "## pnputil AMD/display-related drivers"
if (@($pnpUtilParsed).Count -eq 0) { L "(none parsed / pnputil unavailable)" }
else {
  foreach ($d in $pnpUtilParsed) {
    L ("- PublishedName: " + $d.PublishedName)
    L ("  OriginalName: " + $d.OriginalName)
    L ("  ClassName: " + $d.ClassName)
    L ("  DriverVersion: " + $d.DriverVersion)
    L ("  DriverDate: " + $d.DriverDate)
    L ("  ProviderName: " + $d.ProviderName)
  }
}
try {
  $rawPath = Join-Path $OutDir "pnputil_enum_drivers_raw.txt"
  [IO.File]::WriteAllText($rawPath, $pnpUtilText, (New-Object System.Text.UTF8Encoding($false)))
  L ("raw_pnputil_saved: " + $rawPath)
} catch {
  L ("raw_pnputil_save_error: " + $_.Exception.Message)
}
L ""

# ---- Judgment ----
Step "Judgment"
$evidence = New-Object System.Collections.Generic.List[string]
$judgment = "evidence_insufficient"

function Test-Is2622([string]$v) {
  if (-not $v) { return $false }
  # Accept 26.2.2 or 26.02.02 style; reject if only kernel DriverVersion like 32.0.*
  if ($v -match '^\s*26\.2\.2(\b|$)') { return $true }
  if ($v -match '^\s*26\.02\.02(\b|$)') { return $true }
  return $false
}

function Test-LooksLikeAdrenalinProduct([string]$v) {
  if (-not $v) { return $false }
  # Public Adrenalin often YY.M.M ; kernel is 3x.0.xxxxx
  if ($v -match '^\s*\d{2}\.\d{1,2}\.\d{1,2}(\b|$)') { return $true }
  return $false
}

$productVersions = @()
foreach ($h in $uninstallHits) {
  if ($h.DisplayVersion) {
    $productVersions += ,[pscustomobject]@{ source = "uninstall:" + $h.DisplayName; version = [string]$h.DisplayVersion }
  }
}
foreach ($h in $regHits) {
  if ($h.Properties -match 'DisplayVersion=([^;]+)') {
    $productVersions += ,[pscustomobject]@{ source = "registry:" + $h.Path; version = $Matches[1].Trim() }
  }
  if ($h.Properties -match 'RadeonSoftwareVersion=([^;]+)') {
    $productVersions += ,[pscustomobject]@{ source = "registry_radeon:" + $h.Path; version = $Matches[1].Trim() }
  }
}

$confirmed2622 = $false
$confirmedOther = $false
foreach ($pv in $productVersions) {
  $evidence.Add(($pv.source + " => " + $pv.version)) | Out-Null
  if (Test-Is2622 $pv.version) { $confirmed2622 = $true }
  elseif (Test-LooksLikeAdrenalinProduct $pv.version) { $confirmedOther = $true }
}

# WMI 32.0.* alone never confirms 26.2.2
$evidence.Add("WMI/VideoController DriverVersion=32.0.23033.1002 is kernel package version, not public Adrenalin YY.M.M by itself") | Out-Null

if ($confirmed2622 -and -not $confirmedOther) {
  $judgment = "confirmed_26.2.2"
} elseif ($confirmed2622 -and $confirmedOther) {
  # Both seen — prefer explicit 26.2.2 if any uninstall clearly states it
  $judgment = "confirmed_26.2.2"
  $evidence.Add("multiple product versions seen; at least one matches 26.2.2") | Out-Null
} elseif ($confirmedOther) {
  $judgment = "confirmed_other"
} else {
  $judgment = "evidence_insufficient"
  $evidence.Add("no clear Adrenalin public DisplayVersion (YY.M.M) extracted from uninstall/registry") | Out-Null
}

$report.judgment.adrenalin_release = $judgment
$report.judgment.evidence = @($evidence)

L "## Judgment"
L ("adrenalin_release: " + $judgment)
L "evidence:"
foreach ($e in $evidence) { L ("- " + $e) }
L ""
L "## Next env plan (not executed)"
L "- if confirmed_26.2.2: prefer A1 new venv from AMD official full ROCm 7.2.1 publish set"
L "- if A1 fails: A2 new venv PyTorch 2.8 + ROCm 6.4.4"
L "- scheme B (keep 2.9.1, hand-swap runtime) deferred"
L ""
L "=== END ==="

$utf8 = New-Object System.Text.UTF8Encoding($false)
try {
  [IO.File]::WriteAllLines($reportTxt, $lines.ToArray(), $utf8)
  # Shallow JSON
  $jsonObj = [ordered]@{
    milestone = $report.milestone
    generated_at = $report.generated_at
    judgment = $report.judgment
    uninstall_count = @($uninstallHits).Count
    pnp_count = @($pnp).Count
    pnputil_parsed_count = @($pnpUtilParsed).Count
    video_controllers = $video
    uninstall_entries = $uninstallHits
    next_env_plan_if_confirmed_26_2_2 = $report.next_env_plan_if_confirmed_26_2_2
    next_env_plan_if_a1_fails = $report.next_env_plan_if_a1_fails
    deferred = $report.deferred
  }
  [IO.File]::WriteAllText($reportJson, ($jsonObj | ConvertTo-Json -Depth 6), $utf8)
  Write-Host "Wrote $reportTxt"
  Write-Host "Wrote $reportJson"
}
catch {
  Write-Host ("write failed: " + $_.Exception.Message)
  [Environment]::Exit(1)
}

[Environment]::Exit(0)
