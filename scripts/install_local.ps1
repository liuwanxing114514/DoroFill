param(
  [string]$Python = "python",
  [string]$VenvPath = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if (!$VenvPath) { $VenvPath = Join-Path $RepoRoot ".venv" }

Write-Output "DoroFill lightweight install (program only; no checkpoint or LoRA will be downloaded)."
& $Python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 2)"
if ($LASTEXITCODE -ne 0) { throw "Python 3.11+ is required." }

$VenvPython = Join-Path $VenvPath "Scripts\python.exe"
if (!(Test-Path -LiteralPath $VenvPython)) {
  & $Python -m venv $VenvPath
  if ($LASTEXITCODE -ne 0) { throw "Failed to create virtual environment: $VenvPath" }
}

& $VenvPython -m pip install --disable-pip-version-check -e $RepoRoot
if ($LASTEXITCODE -ne 0) { throw "DoroFill dependency installation failed." }

Write-Output "Installed. Start CPU demo/config mode with:"
Write-Output "  powershell -ExecutionPolicy Bypass -File .\scripts\start_dorofill.ps1 -DemoOnly"
Write-Output "No base model or LoRA was installed or downloaded."
