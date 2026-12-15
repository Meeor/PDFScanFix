[CmdletBinding()]
param(
    [string]$PythonExe,
    [string]$Wheelhouse,
    [string]$ModelPath,
    [string]$VCRedistDirectory,
    [string]$BuildEnvironment,
    [string]$OutputDirectory
)

$ErrorActionPreference = 'Stop'
$projectPath = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($projectPath)) {
    $projectPath = Split-Path -Parent $MyInvocation.MyCommand.Path
}
if ([string]::IsNullOrWhiteSpace($projectPath)) {
    throw 'Cannot determine the build script directory.'
}
if ([string]::IsNullOrWhiteSpace($BuildEnvironment)) {
    $BuildEnvironment = Join-Path $projectPath '.venv-build'
}
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $OutputDirectory = Join-Path $projectPath 'dist'
}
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

if (!$VCRedistDirectory) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    if (Test-Path -LiteralPath $vswhere -PathType Leaf) {
        $vsInstall = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Redist.14.Latest -property installationPath |
            Select-Object -First 1
        if ($vsInstall) {
            $VCRedistDirectory = Get-ChildItem -LiteralPath (Join-Path $vsInstall 'VC/Redist/MSVC') -Directory -ErrorAction SilentlyContinue |
                Where-Object Name -Match '^\d+\.\d+\.\d+$' |
                Sort-Object { [version]$_.Name } -Descending |
                ForEach-Object {
                    Get-ChildItem -LiteralPath (Join-Path $_.FullName 'x64') -Filter 'Microsoft.VC*.CRT' -Directory -ErrorAction SilentlyContinue
                } |
                Select-Object -First 1 -ExpandProperty FullName
        }
    }
}
if (!$VCRedistDirectory) { throw 'Supply the licensed Visual Studio desktop x64 CRT REDIST directory with -VCRedistDirectory.' }
$VCRedistDirectory = (Resolve-Path -LiteralPath $VCRedistDirectory).Path
foreach ($name in 'msvcp140.dll','msvcp140_1.dll','vcruntime140.dll','vcruntime140_1.dll') {
    $dll = Join-Path $VCRedistDirectory $name
    if (!(Test-Path -LiteralPath $dll -PathType Leaf)) { throw "Missing CRT REDIST file: $name" }
    $signature = Get-AuthenticodeSignature -LiteralPath $dll
    if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'O=Microsoft Corporation') {
        throw "Microsoft Authenticode validation failed for $name. Use the official desktop x64 REDIST files."
    }
}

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
$savedRedistPath = $env:PDFSCANFIX_VC_REDIST
try {
    # OpenOCR declares the regular wheel for pip. Only PyInstaller and its
    # subprocesses should resolve cv2 from the staged headless wheel.
    $env:PYTHONPATH = $headlessOverlay
    $env:PDFSCANFIX_VC_REDIST = $VCRedistDirectory
    & $venvPython -m PyInstaller --noconfirm --clean --distpath $stagedDistPath --workpath $workPath $specPath
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller could not build the executable.' }
} finally {
    $env:PYTHONPATH = $savedPythonPath
    $env:PDFSCANFIX_VC_REDIST = $savedRedistPath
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
