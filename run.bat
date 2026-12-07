@echo off
REM ============================================================
REM  Smart Expense Approval Agent - one-click start for Windows
REM ============================================================
cd /d "%~dp0"
title Smart Expense Approval Agent

where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python is not installed or not on PATH.
  echo Install Python 3.10 or newer from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during installation.
  pause
  exit /b 1
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 (
  echo [ERROR] Python 3.10 or newer is needed. You have:
  python --version
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating a virtual environment in .venv ...
  python -m venv .venv
  if errorlevel 1 ( pause & exit /b 1 )
)
call ".venv\Scripts\activate.bat"

echo Installing / checking requirements ...
python -m pip install -q --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
  echo [ERROR] Could not install the requirements. Check your internet connection.
  pause
  exit /b 1
)

if not exist ".env" (
  copy ".env.example" ".env" >nul
  echo.
  echo A new .env file was created. Notepad will open it now:
  echo   1. Paste your API key, for example GEMINI_API_KEY=your-key
  echo   2. Save and close Notepad
  echo.
  notepad ".env"
)

echo Starting the server ... the browser opens in a few seconds.
start "" cmd /c "timeout /t 4 >nul & start http://localhost:8000"
python -m app.main
pause
