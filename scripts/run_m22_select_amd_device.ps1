# Probe-only: enumerate torch devices and select AMD Radeon RX 9070 XT by exact name.
param(
  [string]$Python = "D:\app\envs\llm-rocm\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
$Script = Join-Path $PSScriptRoot "m22_select_amd_device.py"
if (-not (Test-Path -LiteralPath $Python)) { throw "Python not found: $Python" }
if (-not (Test-Path -LiteralPath $Script)) { throw "Script not found: $Script" }

Write-Host "[device-select] Python=$Python"
& $Python $Script
exit $LASTEXITCODE
