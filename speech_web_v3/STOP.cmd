@echo off
setlocal
cd /d "%~dp0" || exit /b 1
echo Save any transcripts before stopping. Running jobs will be interrupted.
choice /C YN /M "Stop Speech Web"
if errorlevel 2 exit /b 0
docker compose down
if errorlevel 1 pause
