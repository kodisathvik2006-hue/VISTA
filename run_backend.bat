@echo off
title VISTA - Backend Server (FastAPI)
cd /d "%~dp0backend"
echo ===================================================
echo   VISTA / NEUROVISION - Backend Server
echo   Running on http://127.0.0.1:8000
echo ===================================================
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
pause
