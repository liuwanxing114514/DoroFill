param(
  [ValidateSet(1000,1500,2000)][int]$Steps,
  [string]$DatasetName = "v1_20260716_r1_frozen",
  [string]$RunName = "v1_20260716_r1_frozen",
  [string]$SdScriptsDir = "D:\app\sd-scripts\sd-scripts-main",
  [string]$Python = "D:\app\envs\llm-rocm\Scripts\python.exe",
  [string]$BaseModel = "D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors\animagine-xl-4.0.safetensors"
)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$DatasetRoot = Join-Path $RepoRoot "data\doro\train\$DatasetName"
$RunRoot = Join-Path $RepoRoot "data\doro\train\m4_v1_training_runs\$RunName"
$Output = Join-Path $RunRoot "animagine_xl4_rank16_$Steps"
$Records = Join-Path $RunRoot "records"
$Log = Join-Path $Records "m4_train_${Steps}_console.log"
$DatasetConfig = Join-Path $RunRoot "dataset_runtime_${Steps}.toml"
if (Test-Path -LiteralPath $Output) { throw "Refusing to reuse existing output: $Output" }
New-Item -ItemType Directory -Path $Output | Out-Null
New-Item -ItemType Directory -Force -Path $Records | Out-Null
$trainRoot = (Join-Path $DatasetRoot "images\train").Replace("\", "/")
$runtimeConfig = @"
[general]
resolution = 1024
caption_extension = ".txt"
shuffle_caption = true
keep_tokens = 1
enable_bucket = true
bucket_no_upscale = false
min_bucket_reso = 256
max_bucket_reso = 2048

[[datasets]]
batch_size = 1

  [[datasets.subsets]]
  image_dir = "$trainRoot/standard"
  num_repeats = 1

  [[datasets.subsets]]
  image_dir = "$trainRoot/emotion"
  num_repeats = 1

  [[datasets.subsets]]
  image_dir = "$trainRoot/action"
  num_repeats = 1

  [[datasets.subsets]]
  image_dir = "$trainRoot/scene"
  num_repeats = 1
"@
[System.IO.File]::WriteAllText($DatasetConfig, $runtimeConfig, [System.Text.UTF8Encoding]::new($false))
$env:TORCH_BLAS_PREFER_HIPBLASLT = "1"
$env:MIOPEN_FIND_MODE = "FAST"
Push-Location $SdScriptsDir
try {
  & $Python (Join-Path $RepoRoot "scripts\run_sdxl_rocm.py") (Join-Path $SdScriptsDir "sdxl_train_network.py") `
    --console_log_file=$Log --dataset_config=$DatasetConfig `
    --pretrained_model_name_or_path=$BaseModel --output_dir=$Output --output_name="doro_m4_v1_rank16_step$Steps" `
    --network_module=networks.lora --network_dim=16 --network_alpha=16 --network_train_unet_only `
    --optimizer_type=AdamW --learning_rate=1e-4 --unet_lr=1e-4 --text_encoder_lr=0 `
    --max_train_steps=$Steps --save_every_n_steps=200 --train_batch_size=1 --gradient_accumulation_steps=4 `
    --mixed_precision=fp16 --save_precision=fp16 --gradient_checkpointing --cache_latents --sdpa --seed=20260714
  if ($LASTEXITCODE -ne 0) { throw "Training failed with exit code $LASTEXITCODE" }
}
finally { Pop-Location }
$expectedIntervals = [math]::Floor($Steps / 200)
$stepFiles = @(Get-ChildItem -LiteralPath $Output -Filter "*-step*.safetensors" -File)
$terminalStep = Join-Path $Output ("doro_m4_v1_rank16_step{0}-step{1:D8}.safetensors" -f $Steps, $Steps)
$finalModel = Join-Path $Output ("doro_m4_v1_rank16_step{0}.safetensors" -f $Steps)
$terminalRequired = ($Steps % 200 -eq 0)
$terminalValid = (!$terminalRequired -or (Test-Path -LiteralPath $terminalStep))
if ($stepFiles.Count -ne $expectedIntervals -or !$terminalValid -or !(Test-Path -LiteralPath $finalModel)) {
  throw "Training process returned without expected checkpoints: intervals=$($stepFiles.Count)/$expectedIntervals terminal_required=$terminalRequired terminal=$(Test-Path -LiteralPath $terminalStep) final=$(Test-Path -LiteralPath $finalModel)"
}
