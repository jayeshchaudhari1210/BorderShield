@echo off
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    py -3.14 -m venv .venv
    if errorlevel 1 (
        echo Python 3.14 is required. Install it, then rerun this script.
        exit /b 1
    )
    .venv\Scripts\python.exe -m pip install -r requirements-cpu.lock
    if errorlevel 1 exit /b 1
    .venv\Scripts\python.exe -m pip install --no-deps -e .
    if errorlevel 1 exit /b 1
)

if "%~1"=="" (
    .venv\Scripts\python.exe -m bordershield menu
) else (
    .venv\Scripts\python.exe -m bordershield %*
)
