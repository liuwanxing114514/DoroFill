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
$Final1000 = Join-Path $RunRoot "animagine_xl4_rank16_1000\doro_m4_v1_rank16_step1000.safetensors"
$Final1500 = Join-Path $RunRoot "animagine_xl4_rank16_1500\doro_m4_v1_rank16_step1500.safetensors"
foreach ($path in @($StatusPath,$Final1000,$Final1500)) { if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing completed prerequisite: $path" } }
if (Test-Path -LiteralPath (Join-Path $RunRoot 'animagine_xl4_rank16_2000')) { throw "Refusing to reuse 2000-step output" }
$prior = Get-Content -LiteralPath $StatusPath -Raw -Encoding utf8 | ConvertFrom-Json
$status = [ordered]@{
  dataset = $DatasetName
  run_name = $RunName
  state = "training"
  started_at = $prior.started_at
  recovery = [ordered]@{
    reason = "1500-step validation incorrectly required a non-200-aligned interval checkpoint; final model was valid"
    prior_error = $prior.error
    resumed_at = (Get-Date).ToString('o')
  }
  runs = @(
    [ordered]@{ steps=1000; state="complete"; started_at=$prior.runs[0].started_at; completed_at=$prior.runs[0].completed_at },
    [ordered]@{ steps=1500; state="complete"; started_at=$prior.runs[1].started_at; completed_at=(Get-Item -LiteralPath $Final1500).LastWriteTime.ToString('o') },
    [ordered]@{ steps=2000; state="running"; started_at=(Get-Date).ToString('o') }
  )
}
function Save-Status { $status | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath $StatusPath -Encoding utf8 }
Save-Status
try {
  & (Join-Path $PSScriptRoot 'run_m4_lora_train.ps1') -Steps 2000 -DatasetName $DatasetName -RunName $RunName -SdScriptsDir $SdScriptsDir -Python $Python -BaseModel $BaseModel
  if ($LASTEXITCODE -ne 0) { throw "2000-step training failed" }
  $status.runs[2].state = 'complete'
  $status.runs[2] | Add-Member -NotePropertyName completed_at -NotePropertyValue (Get-Date).ToString('o')
  $status.state = 'complete'
  $status['completed_at'] = (Get-Date).ToString('o')
  Save-Status
}
catch {
  $status.state = 'failed'
  $status['error'] = $_.Exception.Message
  $status['failed_at'] = (Get-Date).ToString('o')
  Save-Status
  throw
}
