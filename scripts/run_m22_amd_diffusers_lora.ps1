# M2.2 single LoRA minimal validation launcher (offline, deletable).
# Does not modify DoroFill main app path or dependencies.
param(
  [string]$Python = "D:\app\envs\dorofill-rocm-721-a1\Scripts\python.exe",
  [string]$Checkpoint = "D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors\animagine-xl-4.0.safetensors",
  [string]$ConfigDir = "D:\app\models\diffusers-configs\stable-diffusion-xl-base-1.0@46216598",
  [string]$Lora = "E:\dorotool\data\doro\train\m4_v1_training_runs\v1_20260716_r1_frozen_retry2\animagine_xl4_rank16_1500\doro_m4_v1_rank16_step1500.safetensors",
  [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $OutDir) {
  $OutDir = Join-Path $RepoRoot "logs\m22_amd_diffusers_lora"
}
$Script = Join-Path $PSScriptRoot "m22_amd_diffusers_lora.py"

if (-not (Test-Path -LiteralPath $Python)) { throw "Python not found: $Python" }
if (-not (Test-Path -LiteralPath $Script)) { throw "Script not found: $Script" }
if (-not (Test-Path -LiteralPath $Checkpoint)) { throw "Checkpoint not found: $Checkpoint" }
if (-not (Test-Path -LiteralPath $ConfigDir)) { throw "ConfigDir not found: $ConfigDir" }
if (-not (Test-Path -LiteralPath $Lora)) { throw "LoRA not found: $Lora" }

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:DIFFUSERS_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

$argList = @(
  $Script,
  "--checkpoint", $Checkpoint,
  "--config-dir", $ConfigDir,
  "--lora", $Lora,
  "--out-dir", $OutDir
)

Write-Host "[M2.2] Python=$Python"
Write-Host "[M2.2] Checkpoint=$Checkpoint"
Write-Host "[M2.2] ConfigDir=$ConfigDir"
Write-Host "[M2.2] Lora=$Lora"
Write-Host "[M2.2] OutDir=$OutDir"

& $Python @argList
exit $LASTEXITCODE
