param(
  [string]$DatasetName = "v1_20260716_r1_frozen",
  [string]$RunName = "v1_20260716_r1_frozen_retry2",
  [string]$SdScriptsDir = "D:\app\sd-scripts\sd-scripts-main",
  [string]$Python = "D:\app\envs\llm-rocm\Scripts\python.exe",
  [string]$BaseModel = "D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors\animagine-xl-4.0.safetensors"
)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$DatasetRoot = Join-Path $RepoRoot "data\doro\train\$DatasetName"
$RunRoot = Join-Path $RepoRoot "data\doro\train\m4_v1_training_runs\$RunName"
$EvalRoot = Join-Path $RunRoot "eval_fixed_30"
$PromptFile = Join-Path $DatasetRoot "prompts\benchmark_prompts_sdxl_gen.txt"
$StatusPath = Join-Path $RunRoot "EVAL_STATUS.json"
$GenScript = Join-Path $SdScriptsDir "sdxl_gen_img.py"
foreach ($path in @($BaseModel,$PromptFile,$GenScript)) { if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing required file: $path" } }
if (Test-Path -LiteralPath $EvalRoot) { throw "Refusing to reuse existing evaluation output: $EvalRoot" }
New-Item -ItemType Directory -Path $EvalRoot | Out-Null
$status = [ordered]@{ state='generating'; dataset=$DatasetName; run_name=$RunName; started_at=(Get-Date).ToString('o'); checkpoints=@() }
function Save-Status { $status | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $StatusPath -Encoding utf8 }
Save-Status
$env:TORCH_BLAS_PREFER_HIPBLASLT = "1"
$env:MIOPEN_FIND_MODE = "FAST"
try {
  foreach ($steps in @(1000,1500,2000)) {
    $Lora = Join-Path $RunRoot "animagine_xl4_rank16_$steps\doro_m4_v1_rank16_step$steps.safetensors"
    if (!(Test-Path -LiteralPath $Lora -PathType Leaf)) { throw "Missing final LoRA: $Lora" }
    $OutDir = Join-Path $EvalRoot "step$steps"
    New-Item -ItemType Directory -Path $OutDir | Out-Null
    $item = [ordered]@{ steps=$steps; state='generating'; started_at=(Get-Date).ToString('o'); lora=$Lora }
    $status.checkpoints += $item
    Save-Status
    Push-Location $SdScriptsDir
    try {
      & $Python $GenScript --ckpt $BaseModel --network_module networks.lora --network_weights $Lora `
        --from_file $PromptFile --outdir $OutDir --sequential_file_name --images_per_prompt 1 `
        --sampler euler_a --fp16 --sdpa --batch_size 1
      if ($LASTEXITCODE -ne 0) { throw "Evaluation generation failed for $steps steps" }
    }
    finally { Pop-Location }
    $images = @(Get-ChildItem -LiteralPath $OutDir -Filter '*.png' -File)
    if ($images.Count -ne 30) { throw "Expected 30 images for $steps steps, found $($images.Count)" }
    $item.state = 'complete'
    $item['completed_at'] = (Get-Date).ToString('o')
    $item['image_count'] = $images.Count
    Save-Status
  }
  & $Python (Join-Path $RepoRoot 'scripts\build_m4_eval_artifacts.py') --dataset-root $DatasetRoot --eval-root $EvalRoot
  if ($LASTEXITCODE -ne 0) { throw "Evaluation artifact build failed" }
  $status.state = 'complete'
  $status['completed_at'] = (Get-Date).ToString('o')
  $status['image_count'] = 90
  Save-Status
}
catch {
  $status.state = 'failed'
  $status['error'] = $_.Exception.Message
  $status['failed_at'] = (Get-Date).ToString('o')
  Save-Status
  throw
}
