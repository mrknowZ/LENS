@echo off
cd /d "%~dp0"
start "" "http://127.0.0.1:8520"
".venv\Scripts\python.exe" -m uvicorn app.demo:app --host 127.0.0.1 --port 8520
pause
