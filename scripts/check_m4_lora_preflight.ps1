param(
  [string]$DatasetName = "v1_20260716_r1_frozen",
  [string]$SdScriptsDir = "D:\app\sd-scripts\sd-scripts-main",
  [string]$Python = "D:\app\envs\llm-rocm\Scripts\python.exe",
  [string]$BaseModel = "D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors\animagine-xl-4.0.safetensors"
)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Dataset = Join-Path $RepoRoot "data\doro\train\$DatasetName"
$TrainScript = Join-Path $SdScriptsDir "sdxl_train_network.py"
foreach ($Path in @($Python, $BaseModel, $TrainScript, (Join-Path $Dataset "dataset.toml"), (Join-Path $Dataset "records\manifest.csv"), (Join-Path $Dataset "prompts\benchmark_prompts.json"))) {
  if (!(Test-Path -LiteralPath $Path -PathType Leaf)) { throw "Missing required file: $Path" }
}
if ((Get-Item -LiteralPath $BaseModel).Length -lt 6000000000) { throw "Base model is incomplete" }
& $Python -c "import torch,PIL; assert torch.__version__=='2.9.1+rocm7.2.1'; assert torch.version.hip.startswith('7.2'); assert torch.cuda.is_available(); print('python_rocm_ok',torch.__version__,torch.version.hip,torch.cuda.get_device_name(0),torch.cuda.get_device_properties(0).total_memory,'Pillow',PIL.__version__)"
if ($LASTEXITCODE -ne 0) { throw "ROCm Python check failed" }
& $Python (Join-Path $RepoRoot "scripts\freeze_doro_m4_v1.py") --source $Dataset --audit-only
if ($LASTEXITCODE -ne 0) { throw "Frozen dataset audit failed" }
& $Python -c "import json,pathlib; p=json.load(open(r'$(Join-Path $Dataset 'prompts\benchmark_prompts.json')',encoding='utf-8')); assert len(p['prompts'])==30; assert [x['seed'] for x in p['prompts']]==list(range(2026071401,2026071431)); assert p['common']['lora_weight']==0.85 and p['common']['width']==1024 and p['common']['height']==1024 and p['common']['steps']==28 and p['common']['cfg_scale']==6.5; print('prompt_seed_protocol_ok',len(p['prompts']))"
if ($LASTEXITCODE -ne 0) { throw "Prompt/seed protocol check failed" }
$free = (Get-PSDrive -Name E).Free
if ($free -lt 3500000000) { throw "Need at least 3.5 GB free on E:; found $free" }
Write-Host "PREFLIGHT_OK dataset=$DatasetName free_bytes=$free"
