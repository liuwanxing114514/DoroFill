param(
  [string]$SdScriptsDir = "D:\app\sd-scripts\sd-scripts-main",
  [string]$Python = "D:\app\envs\llm-rocm\Scripts\python.exe",
  [string]$BaseModel = "D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors\animagine-xl-4.0.safetensors"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Dataset = Join-Path $RepoRoot "data\doro\train\m1_validation\manifest.csv"
$Prompts = Join-Path $RepoRoot "data\doro\train\m1_validation\prompts\benchmark_prompts.json"
$TrainScript = Join-Path $SdScriptsDir "sdxl_train_network.py"

Write-Host "== Doro M1 preflight =="
Write-Host "Python: $Python"
& $Python --version
& $Python -c "import torch; print('torch', torch.__version__); print('hip', getattr(torch.version, 'hip', None)); print('cuda_available', torch.cuda.is_available()); print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); print('memory', torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 'none')"

if (!(Test-Path -LiteralPath $TrainScript)) {
  throw "Missing sd-scripts entrypoint: $TrainScript"
}
Write-Host "sd-scripts: $TrainScript"

if (!(Test-Path -LiteralPath $BaseModel)) {
  throw "Missing base model file: $BaseModel"
}
$modelItem = Get-Item -LiteralPath $BaseModel
Write-Host ("Base model: {0} bytes at {1}" -f $modelItem.Length, $modelItem.FullName)
if ($modelItem.Length -lt 6000000000) {
  throw "Base model file is too small and likely still downloading or incomplete: $($modelItem.Length) bytes"
}

& $Python -c "import csv,json; rows=list(csv.DictReader(open(r'$Dataset', encoding='utf-8'))); prompts=json.load(open(r'$Prompts', encoding='utf-8'))['prompts']; assert len(rows)==36, len(rows); assert len(prompts)==30, len(prompts); assert {r['caption'].split(',',1)[0] for r in rows} == {'drx_doro'}; print('dataset_rows', len(rows)); print('prompt_count', len(prompts)); print('trigger', 'drx_doro')"
Write-Host "Preflight OK"
