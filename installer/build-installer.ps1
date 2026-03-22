param(
    [string]$Version = "0.1.0",
    [switch]$Clean
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$specPath = Join-Path $repoRoot "WhisperDictation.spec"
$distPath = Join-Path $repoRoot "dist"
$buildPath = Join-Path $repoRoot "build"
$issPath = Join-Path $PSScriptRoot "WhisperDictation.iss"

function Resolve-Python {
    $candidates = @(
        (Join-Path $repoRoot ".venv\Scripts\python.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe")
    )

    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path $candidate)) {
            return $candidate
        }
    }

    $python = Get-Command python -ErrorAction SilentlyContinue
    if ($python -and $python.Source -notlike "*WindowsApps*") {
        return $python.Source
    }

    throw "No usable Python interpreter found. Create .venv or install Python 3.11+."
}

function Resolve-Iscc {
    $candidates = @(
        (Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"),
        (Join-Path $env:ProgramFiles "Inno Setup 6\ISCC.exe")
    )

    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path $candidate)) {
            return $candidate
        }
    }

    $iscc = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($iscc) {
        return $iscc.Source
    }

    throw "Inno Setup 6 is required. Install it so ISCC.exe is available."
}

if ($Clean) {
    if (Test-Path $distPath) {
        Remove-Item -Recurse -Force $distPath
    }
    if (Test-Path $buildPath) {
        Remove-Item -Recurse -Force $buildPath
    }
}

$pythonExe = Resolve-Python
$isccExe = Resolve-Iscc

& $pythonExe -m PyInstaller --noconfirm $specPath
& $isccExe $issPath "/DAppVersion=$Version"
