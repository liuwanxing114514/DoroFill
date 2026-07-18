# A1: Create D:\app\envs\dorofill-rocm-721-a1 from dual local sources.
#   - 6 packages: D:\app\wheels\
#   - rocm_sdk_devel: D:\app\downloads\amd-repo-rocm-rel-7.2.1\ (manual Thunder download)
# Does NOT download. Does NOT touch llm-rocm. Does NOT copy DLLs or change PATH.
# Does NOT install Diffusers/PEFT. Does NOT enter M2.2.
param(
  [string]$Python312 = "C:\Users\lwx\AppData\Local\Programs\Python\Python312\python.exe",
  [string]$VenvDir = "D:\app\envs\dorofill-rocm-721-a1",
  [string]$WheelDir = "D:\app\wheels",
  [string]$DevelDir = "D:\app\downloads\amd-repo-rocm-rel-7.2.1",
  [string]$RepoRoot = "",
  [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"

if (-not $RepoRoot) { $RepoRoot = Split-Path -Parent $PSScriptRoot }
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot "logs\a1_rocm721_official" }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# Exact filenames + expected sizes (bytes). devel size from AMD official Content-Length.
$packages = @(
  [ordered]@{
    file_name = "rocm_sdk_core-7.2.1-py3-none-win_amd64.whl"
    source_dir = $WheelDir
    expected_bytes = [int64]644793492
    version_token = "7.2.1"
  }
  [ordered]@{
    file_name = "rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl"
    source_dir = $WheelDir
    expected_bytes = [int64]489964648
    version_token = "7.2.1"
  }
  [ordered]@{
    file_name = "rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl"
    source_dir = $DevelDir
    expected_bytes = [int64]232840013
    version_token = "7.2.1"
  }
  [ordered]@{
    file_name = "rocm-7.2.1.tar.gz"
    source_dir = $WheelDir
    expected_bytes = [int64]15940
    version_token = "7.2.1"
  }
  [ordered]@{
    file_name = "torch-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl"
    source_dir = $WheelDir
    expected_bytes = [int64]821065907
    version_token = "2.9.1+rocm7.2.1"
  }
  [ordered]@{
    file_name = "torchvision-0.24.1+rocm7.2.1-cp312-cp312-win_amd64.whl"
    source_dir = $WheelDir
    expected_bytes = [int64]1863312
    version_token = "0.24.1+rocm7.2.1"
  }
  [ordered]@{
    file_name = "torchaudio-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl"
    source_dir = $WheelDir
    expected_bytes = [int64]514708
    version_token = "2.9.1+rocm7.2.1"
  }
)

# Install order (paths resolved after preflight).
$installOrder = @(
  "rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
  "rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl",
  "rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
  "rocm-7.2.1.tar.gz",
  "torch-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl",
  "torchvision-0.24.1+rocm7.2.1-cp312-cp312-win_amd64.whl",
  "torchaudio-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl"
)

function Get-Sha256Lower([string]$Path) {
  return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

Write-Host "=== A1 preflight: dual-source package check (no download) ==="
$records = @()
$failures = New-Object System.Collections.Generic.List[string]

foreach ($pkg in $packages) {
  $name = [string]$pkg.file_name
  $dir = [string]$pkg.source_dir
  $expected = [int64]$pkg.expected_bytes
  $token = [string]$pkg.version_token
  $path = Join-Path $dir $name

  $rec = [ordered]@{
    file_name = $name
    source_dir = $dir
    path = $path
    expected_bytes = $expected
    version_token = $token
    exists = $false
    bytes = $null
    sha256 = $null
    ok = $false
    error = $null
  }

  if ($name -notlike "*$token*") {
    $msg = "NAME/VERSION mismatch: '$name' missing token '$token'"
    $rec.error = $msg
    $failures.Add($msg) | Out-Null
    $records += ,[pscustomobject]$rec
    continue
  }

  # Strict filename set only (no alternate names).
  if (-not (Test-Path -LiteralPath $path)) {
    $msg = "MISSING: $path"
    $rec.error = $msg
    $failures.Add($msg) | Out-Null
    $records += ,[pscustomobject]$rec
    continue
  }

  $item = Get-Item -LiteralPath $path
  if ($item.Name -ne $name) {
    $msg = "FILENAME mismatch at path: expected='$name' actual='$($item.Name)'"
    $rec.error = $msg
    $failures.Add($msg) | Out-Null
    $records += ,[pscustomobject]$rec
    continue
  }

  $bytes = [int64]$item.Length
  $rec.exists = $true
  $rec.bytes = $bytes

  if ($bytes -ne $expected) {
    $msg = "SIZE mismatch: $name expected=$expected actual=$bytes path=$path"
    $rec.error = $msg
    $failures.Add($msg) | Out-Null
    $records += ,[pscustomobject]$rec
    continue
  }

  $sha = Get-Sha256Lower $path
  $rec.sha256 = $sha
  $rec.ok = $true
  $records += ,[pscustomobject]$rec
  Write-Host ("OK {0} bytes={1} sha256={2}" -f $name, $bytes, $sha)
}

$manifestTxt = Join-Path $OutDir "preflight_packages.txt"
$manifestJson = Join-Path $OutDir "preflight_packages.json"
$utf8 = New-Object System.Text.UTF8Encoding($false)

$lines = New-Object System.Collections.Generic.List[string]
$lines.Add("=== A1 dual-source preflight ===") | Out-Null
$lines.Add(("generated_at: " + (Get-Date).ToString("o"))) | Out-Null
$lines.Add(("wheel_dir: " + $WheelDir)) | Out-Null
$lines.Add(("devel_dir: " + $DevelDir)) | Out-Null
$lines.Add(("venv_dir: " + $VenvDir)) | Out-Null
$lines.Add(("failure_count: " + $failures.Count)) | Out-Null
$lines.Add("") | Out-Null
foreach ($r in $records) {
  $lines.Add(("- " + $r.file_name)) | Out-Null
  $lines.Add(("  path=" + $r.path)) | Out-Null
  $lines.Add(("  exists=" + $r.exists)) | Out-Null
  $lines.Add(("  bytes=" + $r.bytes)) | Out-Null
  $lines.Add(("  expected_bytes=" + $r.expected_bytes)) | Out-Null
  $lines.Add(("  sha256=" + $r.sha256)) | Out-Null
  $lines.Add(("  ok=" + $r.ok)) | Out-Null
  if ($r.error) { $lines.Add(("  error=" + $r.error)) | Out-Null }
  $lines.Add("") | Out-Null
}
[IO.File]::WriteAllLines($manifestTxt, $lines.ToArray(), $utf8)

$manifestObj = [ordered]@{
  generated_at = (Get-Date).ToString("o")
  wheel_dir = $WheelDir
  devel_dir = $DevelDir
  venv_dir = $VenvDir
  failure_count = $failures.Count
  failures = @($failures)
  packages = $records
}
[IO.File]::WriteAllText($manifestJson, ($manifestObj | ConvertTo-Json -Depth 8), $utf8)
Write-Host "Wrote $manifestTxt"
Write-Host "Wrote $manifestJson"

if ($failures.Count -gt 0) {
  Write-Host "PREFLIGHT FAILED — venv NOT created. Failures:"
  foreach ($f in $failures) { Write-Host ("  - " + $f) }
  throw ("A1 preflight failed with {0} error(s). See {1}" -f $failures.Count, $manifestTxt)
}

$pathByName = @{}
foreach ($r in $records) { $pathByName[$r.file_name] = $r.path }

if (-not (Test-Path -LiteralPath $Python312)) {
  throw "Python 3.12 not found: $Python312 (adjust -Python312)"
}
if (Test-Path -LiteralPath $VenvDir) {
  throw "Venv already exists (refusing overwrite): $VenvDir"
}

Write-Host "CREATE venv $VenvDir"
& $Python312 -m venv $VenvDir
$venvPy = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPy)) { throw "venv python missing: $venvPy" }

Write-Host "UPGRADE pip"
& $venvPy -m pip install --upgrade pip wheel setuptools

$logInstall = Join-Path $OutDir "pip_install_log.txt"
"" | Set-Content -LiteralPath $logInstall -Encoding UTF8

foreach ($name in $installOrder) {
  $p = $pathByName[$name]
  Write-Host "PIP INSTALL $name"
  Write-Host "  from $p"
  & $venvPy -m pip install --no-cache-dir $p 2>&1 | Tee-Object -FilePath $logInstall -Append
  if ($LASTEXITCODE -ne 0) {
    throw "pip install failed for $name exit=$LASTEXITCODE"
  }
}

Write-Host "SAVE freeze / show"
$freezePath = Join-Path $OutDir "pip_freeze.txt"
$showTorch = Join-Path $OutDir "pip_show_torch.txt"
$showCore = Join-Path $OutDir "pip_show_rocm_sdk_core.txt"
& $venvPy -m pip freeze | Set-Content -LiteralPath $freezePath -Encoding UTF8
& $venvPy -m pip show torch | Set-Content -LiteralPath $showTorch -Encoding UTF8
& $venvPy -m pip show rocm-sdk-core | Set-Content -LiteralPath $showCore -Encoding UTF8

$summary = @(
  "venv=$VenvDir"
  "python=$venvPy"
  "wheel_dir=$WheelDir"
  "devel_dir=$DevelDir"
  "llm_rocm_untouched=D:\app\envs\llm-rocm"
  "no_system_rocm71_link=true"
  "no_dll_copy=true"
  "no_path_change=true"
  "no_diffusers_peft=true"
  "no_download=true"
  "preflight=$manifestTxt"
  "freeze=$freezePath"
  "show_torch=$showTorch"
  "show_rocm_sdk_core=$showCore"
  "next=A1-V1 only; V2a only after V1 pass; V2b/V3 only after V2a pass"
)
$summaryPath = Join-Path $OutDir "install_summary.txt"
$summary | Set-Content -LiteralPath $summaryPath -Encoding UTF8
Write-Host "Wrote $summaryPath"
Write-Host "A1 install complete. Next: A1-V1 only."
[Environment]::Exit(0)
