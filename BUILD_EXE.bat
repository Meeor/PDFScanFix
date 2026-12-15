@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
echo Building PDFScanFix Windows x64 portable EXE...
echo Requires Python 3.12 x64 and official Visual Studio x64 CRT REDIST.
echo Internet is required for the initial dependency and model downloads.
echo.
where powershell.exe >nul 2>&1
if errorlevel 1 goto missingps
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_portable.ps1" %*
if errorlevel 1 goto failed
if not exist "%~dp0dist\PDFScanFix.exe" goto failed
echo.
echo BUILD SUCCESS: dist\PDFScanFix.exe
start "" "%~dp0dist"
pause
exit /b 0
:missingps
echo ERROR: Windows PowerShell was not found.
:failed
echo.
echo BUILD FAILED. Review the error above. Any existing EXE may be an older build.
pause
exit /b 1
