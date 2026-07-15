param(
  [switch]$OneShot,
  [string]$Prompt = "happy expression, waving, full body, simple white background, 2d anime illustration",
  [int64]$Seed = 2026071501,
  [int]$Width = 1024,
  [int]$Height = 1024,
  [int]$Steps = 28,
  [double]$Cfg = 6.5,
  [double]$LoraWeight = 0.85,
  [int]$Port = 7861,
  [string]$Python = "D:\app\envs\llm-rocm\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = "$RepoRoot\src;$env:PYTHONPATH"
$env:TORCH_BLAS_PREFER_HIPBLASLT = "1"
$env:MIOPEN_FIND_MODE = "FAST"

$arguments = @(
  "-m", "dorofill.direct_app",
  "--prompt", $Prompt,
  "--seed", $Seed,
  "--width", $Width,
  "--height", $Height,
  "--steps", $Steps,
  "--cfg", $Cfg,
  "--lora-weight", $LoraWeight,
  "--port", $Port
)
if ($OneShot) {
  $arguments += "--one-shot"
}

Push-Location $RepoRoot
try {
  & $Python @arguments
  if ($LASTEXITCODE -ne 0) {
    throw "Local inference exited with code $LASTEXITCODE"
  }
}
finally {
  Pop-Location
}
