@echo off
setlocal
title Vehicle Digital Twin
cd /d "%~dp0"
set "VDT_PYTHON="
if exist "%~dp0.venv\Scripts\python.exe" set "VDT_PYTHON=%~dp0.venv\Scripts\python.exe"
if defined VDT_PYTHON goto launch
for /f "delims=" %%i in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do set "VDT_PYTHON=%%i"
if defined VDT_PYTHON goto launch
for /f "delims=" %%i in ('python -c "import sys;print(sys.executable)" 2^>nul') do set "VDT_PYTHON=%%i"
if defined VDT_PYTHON goto launch
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3") do if not defined VDT_PYTHON if exist "%%~D\python.exe" set "VDT_PYTHON=%%~D\python.exe"
if defined VDT_PYTHON goto launch
echo Python 3.10 or newer was not found. Install Python and enable Add Python to PATH.
pause
exit /b 1
:launch
"%VDT_PYTHON%" "%~dp0launch.py" %*
if errorlevel 1 (echo Startup failed. See README.md for troubleshooting. & pause & exit /b 1)
endlocal
