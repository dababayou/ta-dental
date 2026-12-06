@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Lingkungan .venv belum ada. Lihat README.md bagian "Menjalankan".
  pause
  exit /b 1
)
if not exist model\best.pt (
  echo Bobot model\best.pt belum ada. Lihat model\README.md.
  pause
  exit /b 1
)
rem buka browser setelah server siap (sekitar 6 detik)
start "" cmd /c "timeout /t 6 >nul & start http://127.0.0.1:8000"
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
