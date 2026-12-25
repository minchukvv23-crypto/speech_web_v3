@echo off
setlocal
cd /d "%~dp0" || exit /b 1
where docker >nul 2>&1 || goto :desktop
docker info >nul 2>&1 || goto :desktop
docker compose version || goto :desktop
docker compose config -q || goto :failed
echo Building the two services. The first run may take a while.
docker compose up -d --build --wait --wait-timeout 240 || goto :failed
docker compose exec -T speech-core python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'CUDA is unavailable inside speech-core')" || goto :failed
echo Open http://127.0.0.1:5000/
start "" "http://127.0.0.1:5000/"
exit /b 0

:desktop
echo Start Docker Desktop with WSL 2 and Linux containers, then try again.
pause
exit /b 1

:failed
echo Startup failed. Check NVIDIA GPU access and the output above.
docker compose ps -a
docker compose logs --tail 50
pause
exit /b 1
