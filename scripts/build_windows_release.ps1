param(
    [Parameter(Mandatory=$true)][string]$LoraPath,
    [string]$Python = "C:\Python314\python.exe",
    [string]$IsccPath = "",
    [string]$SignToolPath = "",
    [string]$Certificate = "",
    [string]$CertificatePassword = ""
)

$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ExpectedSize = 85439124
$ExpectedSha = "D7366DABECC111AFF074E44D264D326F9E0B5F3A79198EE93E1399D54E40C1C0"
$Lora = Get-Item -LiteralPath $LoraPath -ErrorAction Stop
if ($Lora.Length -ne $ExpectedSize) { throw "LoRA size mismatch: expected $ExpectedSize, got $($Lora.Length)" }
$ActualSha = (Get-FileHash -LiteralPath $Lora.FullName -Algorithm SHA256).Hash
if ($ActualSha -ne $ExpectedSha) { throw "LoRA SHA-256 mismatch: expected $ExpectedSha, got $ActualSha" }

$BuildPython = Join-Path $Repo ".build_venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $BuildPython)) {
    & $Python -m venv (Join-Path $Repo ".build_venv")
}
& $BuildPython -m pip install --disable-pip-version-check -U pip
& $BuildPython -m pip install --disable-pip-version-check -e $Repo pyinstaller

$Work = Join-Path $Repo "build\windows\m65"
$PyDist = Join-Path $Work "pyinstaller-dist"
$PyWork = Join-Path $Work "pyinstaller-work"
$Stage = Join-Path $Work "stage\DoroFill"
if (Test-Path -LiteralPath $Stage) {
    $ResolvedStage = (Resolve-Path -LiteralPath $Stage).Path
    if (-not $ResolvedStage.StartsWith($Work, [System.StringComparison]::OrdinalIgnoreCase)) { throw "Unsafe stage path: $ResolvedStage" }
    Remove-Item -LiteralPath $ResolvedStage -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $Work, $Stage, (Join-Path $Repo "release\m65") | Out-Null

$IconIco = Join-Path $Repo "assets\branding\doro-icon.ico"
if (-not (Test-Path -LiteralPath $IconIco)) {
    & $BuildPython (Join-Path $Repo "scripts\make_brand_icons.py")
    if ($LASTEXITCODE -ne 0) { throw "Brand icon generation failed" }
}
& $BuildPython -m PyInstaller --noconfirm --clean --windowed --onedir `
    --name DoroFill --paths (Join-Path $Repo "src") `
    --distpath $PyDist --workpath $PyWork --specpath $Work `
    --icon $IconIco `
    --collect-all gradio --collect-all pystray --collect-all pywebview --collect-all safehttpx --collect-all groovy `
    (Join-Path $Repo "src\dorofill\windows_launcher.py")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

Copy-Item -Path (Join-Path $PyDist "DoroFill\*") -Destination $Stage -Recurse -Force
New-Item -ItemType Directory -Force -Path (Join-Path $Stage "resources\branding") | Out-Null
Copy-Item -LiteralPath (Join-Path $Repo "assets\branding\doro-icon.png") -Destination (Join-Path $Stage "resources\branding") -Force
Copy-Item -LiteralPath (Join-Path $Repo "assets\branding\doro-icon.ico") -Destination (Join-Path $Stage "resources\branding") -Force
Copy-Item -LiteralPath (Join-Path $Repo "assets\branding\doro-header.png") -Destination (Join-Path $Stage "resources\branding") -Force
$OptionalGradioSamples = @(
    (Join-Path $Stage "_internal\gradio\media_assets"),
    (Join-Path $Stage "_internal\gradio\test_data")
)
foreach ($SamplePath in $OptionalGradioSamples) {
    if (Test-Path -LiteralPath $SamplePath) {
        $ResolvedSample = (Resolve-Path -LiteralPath $SamplePath).Path
        if (-not $ResolvedSample.StartsWith($Stage, [System.StringComparison]::OrdinalIgnoreCase)) { throw "Unsafe sample path: $ResolvedSample" }
        Remove-Item -LiteralPath $ResolvedSample -Recurse -Force
    }
}
New-Item -ItemType Directory -Force -Path `
    (Join-Path $Stage "resources\config"), `
    (Join-Path $Stage "resources\schemas"), (Join-Path $Stage "resources\setup-guides"), `
    (Join-Path $Stage "characters\builtin\doro"), `
    (Join-Path $Stage "characters\installed"), (Join-Path $Stage "models\checkpoints"), `
    (Join-Path $Stage "models\loras"), (Join-Path $Stage "packages"), `
    (Join-Path $Stage "state"), (Join-Path $Stage "logs"), (Join-Path $Stage "outputs") | Out-Null
Copy-Item -LiteralPath (Join-Path $Repo "config\model_catalog.json") -Destination (Join-Path $Stage "resources\config") -Force
Copy-Item -LiteralPath (Join-Path $Repo "config\export.json") -Destination (Join-Path $Stage "resources\config") -Force
Copy-Item -LiteralPath (Join-Path $Repo "config\hardware_compatibility.json") -Destination (Join-Path $Stage "resources\config") -Force
Copy-Item -LiteralPath (Join-Path $Repo "config\sdcpp_runtime.json") -Destination (Join-Path $Stage "resources\config") -Force
Copy-Item -LiteralPath (Join-Path $Repo "schemas\character.schema.json") -Destination (Join-Path $Stage "resources\schemas") -Force
Copy-Item -LiteralPath (Join-Path $Repo "docs\setup-guides\*") -Destination (Join-Path $Stage "resources\setup-guides") -Force
Copy-Item -LiteralPath (Join-Path $Repo "characters\doro\character.json") -Destination (Join-Path $Stage "characters\builtin\doro") -Force
& $BuildPython (Join-Path $Repo "scripts\build_builtin_db.py") --characters (Join-Path $Repo "characters") --out (Join-Path $Repo "resources\builtin.db")
if ($LASTEXITCODE -ne 0) { throw "builtin.db build failed" }
Copy-Item -LiteralPath (Join-Path $Repo "resources\builtin.db") -Destination (Join-Path $Stage "resources\builtin.db") -Force
Copy-Item -LiteralPath $Lora.FullName -Destination (Join-Path $Stage "models\loras\doro_m4_v1_rank16_step1500.safetensors") -Force
Set-Content -LiteralPath (Join-Path $Stage ".dorofill-install-root") -Value "DoroFill 0.6.5" -Encoding UTF8

& $BuildPython (Join-Path $Repo "scripts\audit_windows_release.py") $Stage --report (Join-Path $Work "content-audit.json")
if ($LASTEXITCODE -ne 0) { throw "Release content audit failed" }

if ($SignToolPath -and $Certificate) {
    & $SignToolPath sign /fd SHA256 /f $Certificate /p $CertificatePassword /tr http://timestamp.digicert.com /td SHA256 (Join-Path $Stage "DoroFill.exe")
    & $SignToolPath verify /pa /v (Join-Path $Stage "DoroFill.exe")
}

if (-not $IsccPath) {
    $Candidates = @(
        (Join-Path $Repo ".tools\innosetup6\ISCC.exe"),
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
        "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
        "$env:ProgramFiles\Inno Setup 6\ISCC.exe"
    )
    $IsccPath = $Candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}
if (-not $IsccPath -or -not (Test-Path -LiteralPath $IsccPath)) { throw "Inno Setup 6 ISCC.exe not found" }
& $IsccPath (Join-Path $Repo "installer\DoroFill.iss")
if ($LASTEXITCODE -ne 0) { throw "Inno Setup build failed" }

$Setup = Join-Path $Repo "release\m65\DoroFill-Setup.exe"
if ($SignToolPath -and $Certificate) {
    & $SignToolPath sign /fd SHA256 /f $Certificate /p $CertificatePassword /tr http://timestamp.digicert.com /td SHA256 $Setup
    & $SignToolPath verify /pa /v $Setup
}
$Artifacts = @((Join-Path $Stage "DoroFill.exe"), $Setup)
$Artifacts | ForEach-Object {
    $Item = Get-Item -LiteralPath $_
    $Hash = (Get-FileHash -LiteralPath $_ -Algorithm SHA256).Hash
    Write-Output "$($Item.FullName)`t$($Item.Length)`t$Hash"
}
