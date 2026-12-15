@echo off
REM Batu Voice Agent — Created by Ankit (@Madryon). All Rights Reserved.
REM Notice: Please take permission from Ankit before modifying or redistributing this repository.
setlocal
cd /d "%~dp0"
set "BATU_HOME=%~dp0"
set "PYTHONPATH=%~dp0src"

if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY=%~dp0.venv\Scripts\python.exe"
    set "PYW=%~dp0.venv\Scripts\pythonw.exe"
) else if exist "%~dp0.venv-win\Scripts\python.exe" (
    set "PY=%~dp0.venv-win\Scripts\python.exe"
    set "PYW=%~dp0.venv-win\Scripts\pythonw.exe"
) else if exist "%USERPROFILE%\.batu_runtime\win\Scripts\python.exe" (
    set "PY=%USERPROFILE%\.batu_runtime\win\Scripts\python.exe"
    set "PYW=%USERPROFILE%\.batu_runtime\win\Scripts\pythonw.exe"
) else (
    echo [Batu USB] First-time Windows runtime setup into "%USERPROFILE%\.batu_runtime\win"...
    if not exist "%USERPROFILE%\.batu_runtime" mkdir "%USERPROFILE%\.batu_runtime"
    where uv >nul 2>nul
    if %errorlevel%==0 (
        uv venv "%USERPROFILE%\.batu_runtime\win"
        uv pip install --python "%USERPROFILE%\.batu_runtime\win\Scripts\python.exe" -r "%~dp0requirements.txt"
    ) else (
        python -m venv "%USERPROFILE%\.batu_runtime\win"
        "%USERPROFILE%\.batu_runtime\win\Scripts\python.exe" -m pip install -r "%~dp0requirements.txt"
    )
    set "PY=%USERPROFILE%\.batu_runtime\win\Scripts\python.exe"
    set "PYW=%USERPROFILE%\.batu_runtime\win\Scripts\pythonw.exe"
)

if "%~1"=="" (
    start "" "%PYW%" -m batu.main
) else (
    "%PY%" -m batu.main %*
)
endlocal
