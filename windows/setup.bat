@echo off
rem One-time setup on Windows: the .venv and the packages (the same requirements.txt as on the Mac).
cd /d "%~dp0.."
py -m venv .venv || exit /b 1
.venv\Scripts\python -m pip install -r requirements.txt
pause
