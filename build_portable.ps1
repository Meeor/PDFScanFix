[CmdletBinding()]
param(
    [string]$PythonExe,
    [string]$Wheelhouse,
    [string]$ModelPath,
    [string]$BuildEnvironment = (Join-Path $PSScriptRoot '.venv-build'),
    [string]$OutputDirectory = (Join-Path $PSScriptRoot 'dist')
)

$ErrorActionPreference = 'Stop'
$projectPath = $PSScriptRoot
$packagingPath = Join-Path $projectPath 'packaging'
$packageCache = Join-Path $projectPath 'packaging-cache'
$distPath = [IO.Path]::GetFullPath($OutputDirectory)
$modelName = 'openocr_det_model.onnx'
$modelSha256 = '51D2362DDEFD987328E852B8196058D1CF11909A0D30BBA8207EABF1F18F0881'
$modelUrl = "https://github.com/Topdu/OpenOCR/releases/download/develop0.0.1/$modelName"
$modelTarget = Join-Path $packageCache $modelName

if ($env:OS -ne 'Windows_NT') { throw 'Windows x64 is required to build PDFScanFix.exe.' }
if (!$PythonExe) {
    $PythonExe = & py -3.12 -c 'import sys; print(sys.executable)'
    if ($LASTEXITCODE -ne 0) { throw 'Install CPython 3.12 x64 or pass -PythonExe.' }
}
& $PythonExe -c "import sys, platform; raise SystemExit(sys.version_info[:2] != (3, 12) or platform.machine().upper() not in ('AMD64', 'X86_64') or sys.maxsize <= 2**32)"
if ($LASTEXITCODE -ne 0) { throw 'CPython 3.12 x64 is required.' }

New-Item -ItemType Directory -Path $packageCache -Force | Out-Null
if ($ModelPath) {
    $modelSource = (Resolve-Path -LiteralPath $ModelPath).Path
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $modelSource).Hash -ne $modelSha256) {
        throw 'The supplied OpenOCR model does not match the pinned SHA-256.'
    }
    if ($modelSource -ne $modelTarget) { Copy-Item -LiteralPath $modelSource -Destination $modelTarget -Force }
}
if (!(Test-Path -LiteralPath $modelTarget -PathType Leaf)) {
    $partialModel = Join-Path $packageCache "$modelName.part"
    try {
        Invoke-WebRequest -Uri $modelUrl -UseBasicParsing -OutFile $partialModel
        if ((Get-FileHash -Algorithm SHA256 -LiteralPath $partialModel).Hash -ne $modelSha256) {
            throw 'The downloaded OpenOCR model does not match the pinned SHA-256.'
        }
        Move-Item -LiteralPath $partialModel -Destination $modelTarget
    } finally {
        if (Test-Path -LiteralPath $partialModel) { Remove-Item -LiteralPath $partialModel -Force }
    }
}
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $modelTarget).Hash -ne $modelSha256) {
    throw 'The cached OpenOCR model is invalid. Supply the pinned model with -ModelPath.'
}

$venvPython = Join-Path $BuildEnvironment 'Scripts/python.exe'
if (!(Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    & $PythonExe -m venv $BuildEnvironment
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the isolated build environment.' }
}
& $venvPython -c "import sys, platform; raise SystemExit(sys.version_info[:2] != (3, 12) or platform.machine().upper() not in ('AMD64', 'X86_64') or sys.maxsize <= 2**32 or sys.base_prefix == sys.prefix)"
if ($LASTEXITCODE -ne 0) { throw 'Use a CPython 3.12 x64 virtual environment.' }
if (Select-String -LiteralPath (Join-Path $BuildEnvironment 'pyvenv.cfg') -Pattern '^include-system-site-packages\s*=\s*true' -Quiet) {
    throw 'Use an isolated virtual environment without system site-packages.'
}

$wheelArgs = @('--disable-pip-version-check', '--only-binary=:all:', '--require-hashes')
if ($Wheelhouse) {
    $wheelArgs += @('--no-index', '--find-links', (Resolve-Path -LiteralPath $Wheelhouse).Path)
}
$lockPath = Join-Path $packagingPath 'requirements-win64.lock'
& $venvPython -m pip install @wheelArgs -r $lockPath
if ($LASTEXITCODE -ne 0) { throw 'Could not install the pinned build wheels.' }
& $venvPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'The build environment has incompatible Python dependencies.' }

$headlessLock = Join-Path $packagingPath 'requirements-opencv-headless-win64.lock'
$headlessOverlay = Join-Path $packageCache 'opencv-headless-overlay'
& $venvPython -m pip install @wheelArgs --no-deps --no-compile --upgrade --target $headlessOverlay -r $headlessLock
if ($LASTEXITCODE -ne 0) { throw 'Could not stage the pinned headless OpenCV wheel.' }

$workPath = Join-Path $projectPath 'build'
$specPath = Join-Path $packagingPath 'PDFScanFix.spec'
$stagedDistPath = Join-Path $workPath 'portable'
$savedPythonPath = $env:PYTHONPATH
try {
    # OpenOCR declares the regular wheel for pip. Only PyInstaller and its
    # subprocesses should resolve cv2 from the staged headless wheel.
    $env:PYTHONPATH = $headlessOverlay
    & $venvPython -m PyInstaller --noconfirm --clean --distpath $stagedDistPath --workpath $workPath $specPath
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller could not build the executable.' }
} finally {
    $env:PYTHONPATH = $savedPythonPath
}
$stagedExePath = Join-Path $stagedDistPath 'PDFScanFix.exe'
if (!(Test-Path -LiteralPath $stagedExePath -PathType Leaf)) { throw 'PDFScanFix.exe was not produced.' }

New-Item -ItemType Directory -Path $distPath -Force | Out-Null
$exePath = Join-Path $distPath 'PDFScanFix.exe'
if (Test-Path -LiteralPath $exePath -PathType Leaf) {
    [IO.File]::Replace($stagedExePath, $exePath, [NullString]::Value)
} else {
    [IO.File]::Move($stagedExePath, $exePath)
}

Copy-Item -LiteralPath (Join-Path $packagingPath 'THIRD-PARTY-NOTICES.md') -Destination $distPath -Force
Get-FileHash -Algorithm SHA256 -LiteralPath $exePath
