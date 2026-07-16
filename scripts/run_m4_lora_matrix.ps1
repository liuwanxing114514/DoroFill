param(
  [string]$DatasetName = "v1_20260716_r1_frozen",
  [string]$RunName = "v1_20260716_r1_frozen_retry2",
  [string]$SdScriptsDir = "D:\app\sd-scripts\sd-scripts-main",
  [string]$Python = "D:\app\envs\llm-rocm\Scripts\python.exe",
  [string]$BaseModel = "D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors\animagine-xl-4.0.safetensors"
)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$RunRoot = Join-Path $RepoRoot "data\doro\train\m4_v1_training_runs\$RunName"
$StatusPath = Join-Path $RunRoot "MATRIX_STATUS.json"
if (Test-Path -LiteralPath $RunRoot) { throw "Refusing to reuse existing matrix output: $RunRoot" }
New-Item -ItemType Directory -Path $RunRoot | Out-Null
$status = [ordered]@{
  dataset = $DatasetName
  run_name = $RunName
  state = "preflight"
  started_at = (Get-Date).ToString("o")
  runs = @()
}
function Save-Status { $status | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $StatusPath -Encoding utf8 }
Save-Status
try {
  & (Join-Path $PSScriptRoot "check_m4_lora_preflight.ps1") -DatasetName $DatasetName -SdScriptsDir $SdScriptsDir -Python $Python -BaseModel $BaseModel
  if ($LASTEXITCODE -ne 0) { throw "Preflight failed" }
  $status.state = "training"
  Save-Status
  foreach ($steps in @(1000, 1500, 2000)) {
    $run = [ordered]@{ steps = $steps; state = "running"; started_at = (Get-Date).ToString("o") }
    $status.runs += $run
    Save-Status
    & (Join-Path $PSScriptRoot "run_m4_lora_train.ps1") -Steps $steps -DatasetName $DatasetName -RunName $RunName -SdScriptsDir $SdScriptsDir -Python $Python -BaseModel $BaseModel
    if ($LASTEXITCODE -ne 0) { throw "Training failed at $steps steps" }
    $run.state = "complete"
    $run["completed_at"] = (Get-Date).ToString("o")
    Save-Status
  }
  $status.state = "complete"
  $status["completed_at"] = (Get-Date).ToString("o")
  Save-Status
}
catch {
  $status.state = "failed"
  $status["error"] = $_.Exception.Message
  $status["failed_at"] = (Get-Date).ToString("o")
  Save-Status
  throw
}
