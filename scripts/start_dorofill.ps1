param(
  [switch]$DemoOnly,
  [switch]$Public,
  [switch]$MockForce,
  [string]$Python = "",
  [string]$ComfyUrl = "http://127.0.0.1:8188",
  [string]$DataRoot = "",
  [int]$Port = 7860
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if (!$Python) {
  $VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
  $Python = if (Test-Path -LiteralPath $VenvPython) { $VenvPython } else { "python" }
}
if (!$DataRoot) { $DataRoot = Join-Path $RepoRoot "DoroToolData" }

$env:PYTHONPATH = "$RepoRoot\src;$env:PYTHONPATH"
$arguments = @(
  "-m", "dorofill",
  "--comfy-url", $ComfyUrl,
  "--data-root", $DataRoot,
  "--port", $Port,
  "--deployment", $(if ($Public) { "public" } else { "local" })
)
if ($DemoOnly) { $arguments += "--demo-only" }
if ($MockForce) { $arguments += "--mock-force" }

Write-Output "Starting DoroFill. Models remain external; this launcher never downloads or copies weights."
if ($DemoOnly) { Write-Output "CPU demo/config mode: SDXL generation is disabled; text overlay/export remain available." }

Push-Location $RepoRoot
try {
  & $Python @arguments
  if ($LASTEXITCODE -ne 0) { throw "DoroFill exited with code $LASTEXITCODE" }
}
finally { Pop-Location }
