@echo off
setlocal
cd /d "%~dp0" || exit /b 1
docker compose ps -a
docker compose exec -T speech-core python -m unittest discover -s tests -p test_auto_enhance.py -v || goto :failed
docker compose exec -T speech-core python -c "import torch; print('GPU:',torch.cuda.get_device_name(0))" || goto :failed
docker compose exec -T speech-core python -c "import sys,json,urllib.request; d=json.load(urllib.request.urlopen('http://gigaam:8000/health',timeout=10)); print('GigaAM:',d); sys.exit(0 if d['cuda_available'] else 1)" || goto :failed
echo Checks passed. Test a real recording to verify the models.
pause
exit /b 0

:failed
echo Check failed. Run START.cmd first and check Docker Desktop.
docker compose logs --tail 30
pause
exit /b 1
