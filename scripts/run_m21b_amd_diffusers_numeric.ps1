# M2.1b numeric dtype matrix launcher (offline, deletable).
param(
  [string]$Python = "D:\app\envs\llm-rocm\Scripts\python.exe",
  [string]$Checkpoint = "D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors\animagine-xl-4.0.safetensors",
  [string]$ConfigDir = "D:\app\models\diffusers-configs\stable-diffusion-xl-base-1.0@46216598",
  [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $OutDir) {
  $OutDir = Join-Path $RepoRoot "logs\m21b_amd_diffusers_numeric"
}
$Script = Join-Path $PSScriptRoot "m21b_amd_diffusers_numeric.py"

if (-not (Test-Path -LiteralPath $Python)) { throw "Python not found: $Python" }
if (-not (Test-Path -LiteralPath $Script)) { throw "Script not found: $Script" }
if (-not (Test-Path -LiteralPath $Checkpoint)) { throw "Checkpoint not found: $Checkpoint" }
if (-not (Test-Path -LiteralPath $ConfigDir)) { throw "ConfigDir not found: $ConfigDir" }

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:DIFFUSERS_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"

Write-Host "[M2.1b] Python=$Python"
Write-Host "[M2.1b] Checkpoint=$Checkpoint"
Write-Host "[M2.1b] ConfigDir=$ConfigDir"
Write-Host "[M2.1b] OutDir=$OutDir"

& $Python $Script --checkpoint $Checkpoint --config-dir $ConfigDir --out-dir $OutDir
exit $LASTEXITCODE
