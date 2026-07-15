param(
  [string]$SdScriptsDir = "D:\app\sd-scripts\sd-scripts-main",
  [string]$Python = "D:\app\envs\llm-rocm\Scripts\python.exe",
  [string]$BaseModel = "D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors\animagine-xl-4.0.safetensors"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Config = Join-Path $RepoRoot "configs\m1_sdxl_lora_animagine_xl4.toml"
$Dataset = Join-Path $RepoRoot "data\doro\train\m1_validation\dataset.toml"
$Output = Join-Path $RepoRoot "data\doro\train\m1_validation\outputs\animagine_xl4_rank16_1000"
$Records = Join-Path $RepoRoot "data\doro\train\m1_validation\records"
$LogFile = Join-Path $Records "m1_train_1000_console.log"

if (!(Test-Path -LiteralPath $Python)) {
  throw "Python environment not found or broken: $Python"
}
if (!(Test-Path -LiteralPath $SdScriptsDir)) {
  throw "sd-scripts directory not found: $SdScriptsDir"
}
if (!(Test-Path -LiteralPath $BaseModel)) {
  throw "Base model missing: $BaseModel. Do not download it without explicit approval."
}
$baseModelItem = Get-Item -LiteralPath $BaseModel
if ($baseModelItem.Length -lt 6000000000) {
  throw "Base model file is too small and likely still downloading or incomplete: $($baseModelItem.Length) bytes"
}

New-Item -ItemType Directory -Force -Path $Output | Out-Null
New-Item -ItemType Directory -Force -Path $Records | Out-Null
$env:TORCH_BLAS_PREFER_HIPBLASLT = "1"
$env:MIOPEN_FIND_MODE = "FAST"

Push-Location $SdScriptsDir
try {
  & $Python .\sdxl_train_network.py `
    --console_log_file=$LogFile `
    --dataset_config=$Dataset `
    --pretrained_model_name_or_path=$BaseModel `
    --output_dir=$Output `
    --output_name="doro_m1_animagine_xl4_rank16_step1000" `
    --network_module=networks.lora `
    --network_dim=16 `
    --network_alpha=16 `
    --network_train_unet_only `
    --optimizer_type=AdamW `
    --learning_rate=1e-4 `
    --unet_lr=1e-4 `
    --text_encoder_lr=0 `
    --max_train_steps=1000 `
    --save_every_n_steps=200 `
    --train_batch_size=1 `
    --gradient_accumulation_steps=4 `
    --mixed_precision=fp16 `
    --save_precision=fp16 `
    --gradient_checkpointing `
    --cache_latents `
    --cache_latents_to_disk `
    --sdpa `
    --seed=20260714
}
finally {
  Pop-Location
}
