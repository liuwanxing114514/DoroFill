# Compare D:\app\wheels packages vs AMD official ROCm 7.2.1 (SHA256).
# - MATCH: copy local into DownloadDir (no keep of re-download if already verified)
# - MISSING / MISMATCH: download (or keep) official into DownloadDir only for that file
# Does NOT touch llm-rocm.
param(
  [string]$WheelDir = "D:\app\wheels",
  [string]$DownloadDir = "D:\app\downloads\amd-repo-rocm-rel-7.2.1",
  [string]$BaseUrl = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1",
  [string]$RepoRoot = "",
  [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"

if (-not $RepoRoot) { $RepoRoot = Split-Path -Parent $PSScriptRoot }
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot "logs\a1_rocm721_official" }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
New-Item -ItemType Directory -Force -Path $DownloadDir | Out-Null
New-Item -ItemType Directory -Force -Path $WheelDir | Out-Null

$files = @(
  "rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
  "rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
  "rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl",
  "rocm-7.2.1.tar.gz",
  "torch-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl",
  "torchvision-0.24.1+rocm7.2.1-cp312-cp312-win_amd64.whl",
  "torchaudio-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl"
)

function Get-Sha256([string]$Path) {
  return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Download-Official([string]$Name, [string]$Dest) {
  $url = "$BaseUrl/$Name"
  $urlEncoded = $url -replace '\+', '%2B'
  $parent = Split-Path -Parent $Dest
  New-Item -ItemType Directory -Force -Path $parent | Out-Null
  if (Test-Path -LiteralPath $Dest) { Remove-Item -LiteralPath $Dest -Force }
  Write-Host "DOWNLOAD $Name"
  Write-Host "  -> $Dest"
  $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
  if ($curl) {
    & curl.exe -L --fail --retry 3 --retry-delay 2 -o $Dest $urlEncoded
    if ($LASTEXITCODE -ne 0) {
      & curl.exe -L --fail --retry 3 --retry-delay 2 -o $Dest $url
      if ($LASTEXITCODE -ne 0) { throw "curl failed for $Name exit=$LASTEXITCODE" }
    }
  } else {
    try {
      Invoke-WebRequest -Uri $urlEncoded -OutFile $Dest -UseBasicParsing
    } catch {
      Invoke-WebRequest -Uri $url -OutFile $Dest -UseBasicParsing
    }
  }
  if (-not (Test-Path -LiteralPath $Dest) -or (Get-Item -LiteralPath $Dest).Length -le 0) {
    throw "Download empty/missing: $Dest"
  }
}

$results = @()
$needAnyDownload = $false
$allOk = $true

foreach ($name in $files) {
  $localPath = Join-Path $WheelDir $name
  $destPath = Join-Path $DownloadDir $name
  $localExists = Test-Path -LiteralPath $localPath
  $localBytes = if ($localExists) { [int64](Get-Item -LiteralPath $localPath).Length } else { 0 }
  $localSha = if ($localExists -and $localBytes -gt 0) { Get-Sha256 $localPath } else { $null }

  $status = ""
  $action = ""
  $officialSha = $null
  $officialBytes = 0

  if (-not $localExists -or $localBytes -le 0) {
    # Missing locally: download official into DownloadDir (and WheelDir for cache completeness)
    $needAnyDownload = $true
    Download-Official $name $destPath
    $officialBytes = [int64](Get-Item -LiteralPath $destPath).Length
    $officialSha = Get-Sha256 $destPath
    Copy-Item -LiteralPath $destPath -Destination $localPath -Force
    $status = "LOCAL_MISSING_DOWNLOADED"
    $action = "downloaded_official_to_download_and_wheels"
  } else {
    # Local exists: fetch official to temp, SHA compare; only keep re-download on mismatch
    $tmp = Join-Path $DownloadDir ($name + ".official.tmp")
    Download-Official $name $tmp
    $officialBytes = [int64](Get-Item -LiteralPath $tmp).Length
    $officialSha = Get-Sha256 $tmp
    if ($localSha -eq $officialSha) {
      # Match: use local copy into DownloadDir; discard temp download
      Copy-Item -LiteralPath $localPath -Destination $destPath -Force
      Remove-Item -LiteralPath $tmp -Force
      $status = "MATCH"
      $action = "kept_local_copied_to_download_dir"
    } else {
      $needAnyDownload = $true
      $allOk = $false
      Move-Item -LiteralPath $tmp -Destination $destPath -Force
      # Replace bad local wheel with verified official
      Copy-Item -LiteralPath $destPath -Destination $localPath -Force
      $status = "MISMATCH_REPLACED"
      $action = "replaced_local_with_official"
    }
  }

  $entry = [ordered]@{
    file_name = $name
    status = $status
    action = $action
    local_path = $localPath
    local_bytes = $localBytes
    local_sha256 = $localSha
    official_bytes = $officialBytes
    official_sha256 = $officialSha
    download_path = $destPath
  }
  $results += ,[pscustomobject]$entry
  Write-Host ("RESULT {0} status={1} local_sha={2} official_sha={3}" -f $name, $status, $localSha, $officialSha)
}

# Final integrity: all 7 must exist in DownloadDir with non-zero size
foreach ($name in $files) {
  $p = Join-Path $DownloadDir $name
  if (-not (Test-Path -LiteralPath $p) -or (Get-Item -LiteralPath $p).Length -le 0) {
    throw "DownloadDir incomplete after verify: $p"
  }
}

$matchCount = @($results | Where-Object { $_.status -eq "MATCH" }).Count
$missCount = @($results | Where-Object { $_.status -eq "LOCAL_MISSING_DOWNLOADED" }).Count
$misCount = @($results | Where-Object { $_.status -eq "MISMATCH_REPLACED" }).Count
$readyForInstall = ($matchCount + $missCount + $misCount) -eq $files.Count

$summary = [ordered]@{
  generated_at = (Get-Date).ToString("o")
  base_url = $BaseUrl
  wheel_dir = $WheelDir
  download_dir = $DownloadDir
  match_count = $matchCount
  missing_downloaded_count = $missCount
  mismatch_replaced_count = $misCount
  all_seven_ready = $readyForInstall
  files = $results
}

$jsonPath = Join-Path $OutDir "wheels_vs_official_sha256.json"
$txtPath = Join-Path $OutDir "wheels_vs_official_sha256.txt"
$utf8 = New-Object System.Text.UTF8Encoding($false)
[IO.File]::WriteAllText($jsonPath, ($summary | ConvertTo-Json -Depth 8), $utf8)

$lines = New-Object System.Collections.Generic.List[string]
$lines.Add("=== A1 wheels vs AMD official SHA256 ===") | Out-Null
$lines.Add(("generated_at: " + $summary.generated_at)) | Out-Null
$lines.Add(("match={0} missing_dl={1} mismatch={2} ready={3}" -f $matchCount, $missCount, $misCount, $readyForInstall)) | Out-Null
$lines.Add("") | Out-Null
foreach ($r in $results) {
  $lines.Add(("- {0}" -f $r.file_name)) | Out-Null
  $lines.Add(("  status={0}" -f $r.status)) | Out-Null
  $lines.Add(("  local_sha256={0}" -f $r.local_sha256)) | Out-Null
  $lines.Add(("  official_sha256={0}" -f $r.official_sha256)) | Out-Null
  $lines.Add(("  action={0}" -f $r.action)) | Out-Null
  $lines.Add("") | Out-Null
}
[IO.File]::WriteAllLines($txtPath, $lines.ToArray(), $utf8)
Write-Host "Wrote $txtPath"
Write-Host "Wrote $jsonPath"
Write-Host ("READY_FOR_INSTALL={0}" -f $readyForInstall)
if (-not $readyForInstall) { [Environment]::Exit(2) }
[Environment]::Exit(0)
