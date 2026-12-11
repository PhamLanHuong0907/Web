@echo off
cd /d "%~dp0"
echo Starting SmartTrip AI Web (PA3 + PA5 + GPS) at http://localhost:8000 ...
py -3.14 -m uvicorn app:app --host 0.0.0.0 --port 8000
pause
