# VISTA / NEUROVISION - One-Click Launcher (PowerShell)
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host "  Launching VISTA / NEUROVISION Platform..." -ForegroundColor Cyan
Write-Host "===================================================" -ForegroundColor Cyan

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "`n[1/2] Starting Backend Server (FastAPI)..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$scriptDir\backend'; .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload"

Write-Host "Waiting 3 seconds for backend initialization..." -ForegroundColor Gray
Start-Sleep -Seconds 3

Write-Host "[2/2] Starting Frontend UI (Vite + React)..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$scriptDir\frontend'; npm run dev"

Write-Host "`n===================================================" -ForegroundColor Green
Write-Host "  VISTA is now running!" -ForegroundColor Green
Write-Host "  - Frontend: http://127.0.0.1:5173" -ForegroundColor Green
Write-Host "  - Backend:  http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "  - API Docs: http://127.0.0.1:8000/docs" -ForegroundColor Green
Write-Host "===================================================" -ForegroundColor Green
