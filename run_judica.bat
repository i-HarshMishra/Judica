@echo off
cd /d "%~dp0"
title JUDICA -- Supreme Court Precedent Intelligence Platform
echo =====================================================================
echo   JUDICA: Supreme Court of India Precedent Intelligence Platform
echo   Dataset: 9,986 Verified Supreme Court Cases (2000-2026)
echo   Theme: Executive Obsidian and Amber-Orange
echo =====================================================================
echo.

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found at venv\Scripts\python.exe
    echo         Create it with: py -3.12 -m venv venv ^&^& venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

if not exist "frontend\node_modules" (
    echo [ERROR] Frontend dependencies missing at frontend\node_modules
    echo         Install them with: npm --prefix frontend install
    pause
    exit /b 1
)

if not exist ".env" (
    echo [WARN] .env file not found! Copy .env.example to .env and add your API keys.
)

echo [1/2] Launching Judica FastAPI Backend on http://127.0.0.1:8000 ...
start "Judica Backend (FastAPI :8000)" cmd /k "venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000 --reload --reload-exclude judica_share --reload-exclude frontend --reload-exclude chroma_legal_db --reload-exclude venv"

ping 127.0.0.1 -n 4 >nul

echo [2/2] Launching Judica React Production-Grade Frontend on http://localhost:3000 ...
start "Judica Frontend (Vite :3000)" cmd /k "npm --prefix frontend run dev"

echo.
echo =====================================================================
echo   JUDICA is now running!
echo   Open your browser at:
echo   --^> Platform Web UI:  http://localhost:3000
echo   --^> API Swagger Docs: http://127.0.0.1:8000/docs
echo =====================================================================
pause
