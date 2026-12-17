@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3 -m venv .venv
if not exist .venv\Scripts\python.exe python -m venv .venv
rem Install on the first run, and again whenever requirements.txt changed (e.g. a new dependency after git pull)
copy /b requirements.txt .venv\requirements.now >nul
fc /b .venv\requirements.now .venv\installed.flag >nul 2>&1 || (
  .venv\Scripts\python -m pip install -r requirements.txt && copy /y .venv\requirements.now .venv\installed.flag >nul
)
if not exist .env copy .env.example .env >nul
.venv\Scripts\python main.py
if errorlevel 1 pause
