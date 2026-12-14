@echo off
REM AI Driver Safety System - Quick Start Script for Windows

echo.
echo ====================================================
echo AI Driver Safety Desktop App
echo ====================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python not found. Please install Python 3.8+
    pause
    exit /b 1
)

echo [1/4] Checking Python installation...
python --version

echo.
echo [2/4] Installing requirements...
echo This may take a few minutes...
python -m pip install -q -r requirements.txt

if errorlevel 1 (
    echo Error: Failed to install requirements
    echo Try running: pip install -r requirements.txt
    pause
    exit /b 1
)

echo.
echo [3/4] Running setup...
python setup.py

echo.
echo [4/4] Starting Desktop App...
echo.
echo Dashboard will be available at: http://localhost:5000
echo.
echo Desktop controls:
echo   Start Monitoring - Begin detection
echo   Stop - End monitoring
echo   Open Dashboard - Open browser dashboard
echo.

python desktop_app.py

pause
