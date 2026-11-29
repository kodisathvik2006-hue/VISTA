@echo off
title VISTA / NEUROVISION - One-Click Launcher
echo ===================================================
echo   Launching VISTA / NEUROVISION Platform...
echo ===================================================

echo [1/2] Starting Backend Server (FastAPI)...
start "VISTA Backend" cmd /k "cd /d %~dp0backend && .venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload"

echo Waiting 3 seconds for backend initialization...
timeout /t 3 /nobreak >nul

echo [2/2] Starting Frontend UI (Vite + React)...
start "VISTA Frontend" cmd /k "cd /d %~dp0frontend && npm run dev"

echo.
echo ===================================================
echo   VISTA is now running!
echo   - Frontend: http://127.0.0.1:5173
echo   - Backend:  http://127.0.0.1:8000
echo   - API Docs: http://127.0.0.1:8000/docs
echo ===================================================
echo You can keep this window open or close it.
pause
