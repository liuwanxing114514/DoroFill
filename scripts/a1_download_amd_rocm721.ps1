# A1: Download AMD official ROCm 7.2.1 Windows wheels (read + write downloads only).
# LEGACY / OPTIONAL: current A1 flow uses manual Thunder for missing
#   rocm_sdk_devel only; Agent must NOT run this script and must NOT re-download
#   the 6 packages already present in D:\app\wheels.
# Does NOT install into llm-rocm.
# Safe to delete after use.
param(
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

$files = @(
  "rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
  "rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
  "rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl",
  "rocm-7.2.1.tar.gz",
  "torch-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl",
  "torchvision-0.24.1+rocm7.2.1-cp312-cp312-win_amd64.whl",
  "torchaudio-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl"
)

$manifestPath = Join-Path $OutDir "download_manifest.json"
$manifestTxt = Join-Path $OutDir "download_manifest.txt"
$entries = @()
$lines = New-Object System.Collections.Generic.List[string]
$lines.Add("=== A1 AMD official download manifest ===") | Out-Null
$lines.Add(("base_url: " + $BaseUrl)) | Out-Null
$lines.Add(("download_dir: " + $DownloadDir)) | Out-Null
$lines.Add(("generated_at: " + (Get-Date).ToString("o"))) | Out-Null
$lines.Add("note: NOT from D:\app\wheels legacy cache; NOT installing yet") | Out-Null
$lines.Add("") | Out-Null

foreach ($name in $files) {
  $url = "$BaseUrl/$name"
  # URL-encode '+' in torch wheel names for safety
  $urlEncoded = $url -replace '\+', '%2B'
  $dest = Join-Path $DownloadDir $name
  Write-Host "DOWNLOAD $name"
  Write-Host "  URL $url"

  try {
    Invoke-WebRequest -Uri $urlEncoded -OutFile $dest -UseBasicParsing
  } catch {
    # fallback raw URL if encoding fails
    Write-Host "  retry without encoding..."
    Invoke-WebRequest -Uri $url -OutFile $dest -UseBasicParsing
  }

  if (-not (Test-Path -LiteralPath $dest)) {
    throw "Download missing: $dest"
  }
  $item = Get-Item -LiteralPath $dest
  $sha = (Get-FileHash -LiteralPath $dest -Algorithm SHA256).Hash.ToLowerInvariant()
  $entry = [ordered]@{
    file_name = $name
    url       = $url
    path      = $dest
    bytes     = [int64]$item.Length
    sha256    = $sha
    last_write_time = $item.LastWriteTime.ToString("o")
  }
  $entries += ,[pscustomobject]$entry
  $lines.Add(("- " + $name)) | Out-Null
  $lines.Add(("  bytes=" + $entry.bytes)) | Out-Null
  $lines.Add(("  sha256=" + $sha)) | Out-Null
  $lines.Add(("  path=" + $dest)) | Out-Null
  $lines.Add("") | Out-Null
  Write-Host ("  OK bytes=" + $entry.bytes + " sha256=" + $sha)
}

$utf8 = New-Object System.Text.UTF8Encoding($false)
[IO.File]::WriteAllLines($manifestTxt, $lines.ToArray(), $utf8)
$obj = [ordered]@{
  base_url = $BaseUrl
  download_dir = $DownloadDir
  generated_at = (Get-Date).ToString("o")
  files = $entries
}
[IO.File]::WriteAllText($manifestPath, ($obj | ConvertTo-Json -Depth 6), $utf8)
Write-Host "Wrote $manifestTxt"
Write-Host "Wrote $manifestPath"
[Environment]::Exit(0)
