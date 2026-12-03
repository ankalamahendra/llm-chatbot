@echo off
cd /d "%~dp0"
set BACKEND_PORT=auto
set PORT=8501
set FRONTEND_HOST=127.0.0.1
set OPEN_BROWSER=1
".venv\Scripts\python.exe" start_container.py
pause
