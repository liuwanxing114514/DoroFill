# M2.1b-gate Windows AMD Diffusers BF16 gate launcher (offline, deletable).
# Does not modify DoroFill main app path or dependencies.
param(
  [string]$Python = "D:\app\envs\dorofill-rocm-721-a1\Scripts\python.exe",
  [string]$Checkpoint = "D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors\animagine-xl-4.0.safetensors",
  [string]$ConfigDir = "D:\app\models\diffusers-configs\stable-diffusion-xl-base-1.0@46216598",
  [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $OutDir) {
  $OutDir = Join-Path $RepoRoot "logs\m21b_gate_amd_diffusers"
}
$Script = Join-Path $PSScriptRoot "m21_amd_diffusers_smoke.py"

if (-not (Test-Path -LiteralPath $Python)) {
  throw "Python not found: $Python"
}
if (-not (Test-Path -LiteralPath $Script)) {
  throw "Smoke script not found: $Script"
}
if (-not (Test-Path -LiteralPath $Checkpoint)) {
  throw "Checkpoint not found: $Checkpoint"
}
if (-not (Test-Path -LiteralPath $ConfigDir)) {
  throw "ConfigDir not found: $ConfigDir"
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:DIFFUSERS_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"

$argList = @(
  $Script,
  "--checkpoint", $Checkpoint,
  "--config-dir", $ConfigDir,
  "--out-dir", $OutDir
)

Write-Host "[M2.1b-gate] Python=$Python"
Write-Host "[M2.1b-gate] Checkpoint=$Checkpoint"
Write-Host "[M2.1b-gate] OutDir=$OutDir"
Write-Host "[M2.1b-gate] ConfigDir=$ConfigDir"

& $Python @argList
exit $LASTEXITCODE
