@echo off
setlocal EnableExtensions
REM ===========================================================================
REM  One command for the whole holdout test (see RUNBOOK_HOLDOUT.md).
REM  Double-click this file, or type  run_holdout.bat  in a Command Prompt.
REM  It always works in the folder it lives in: the repository root
REM  (the folder that contains this file, README.md and the scripts folder).
REM  Safe to run again: finished steps are skipped.
REM ===========================================================================
cd /d "%~dp0"
echo.
echo Repository root: %CD%
echo.
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

REM --- 1. uv: installs Python and packages, no admin rights needed ----------
where uv >nul 2>nul
if not errorlevel 1 goto have_uv
if exist "%USERPROFILE%\.local\bin\uv.exe" goto add_uv_path
echo Installing uv, the Python package manager ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
:add_uv_path
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 goto no_uv
:have_uv
for /f "delims=" %%U in ('where uv') do (
    set "UV_EXE=%%U"
    goto uv_found
)
:uv_found
echo Using uv: %UV_EXE%

REM --- 2. project Python environment in .venv, Python 3.12 -----------------
if exist ".venv\Scripts\python.exe" goto have_venv
echo Creating the Python 3.12 environment in .venv, downloading Python if needed ...
"%UV_EXE%" venv -p 3.12 .venv
if errorlevel 1 goto no_venv
:have_venv

REM --- 3. everything else is done by the runner ---------------------------
".venv\Scripts\python.exe" -u scripts\holdout_runner.py %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo Finished.) else (echo Stopped. Read the message above; logs are in the logs folder.)
pause
exit /b %RC%

:no_uv
echo ERROR: uv could not be installed. Install it from https://docs.astral.sh/uv/ and run this file again.
pause
exit /b 1

:no_venv
echo ERROR: could not create the Python environment. Check the internet connection and free disk space.
pause
exit /b 1
