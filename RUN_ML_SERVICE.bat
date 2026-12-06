@echo off
echo ============================================================
echo Starting SpamShield ML Service (Flask)
echo ============================================================
echo.
cd /d "%~dp0ml-service"
py -3 app.py
pause
