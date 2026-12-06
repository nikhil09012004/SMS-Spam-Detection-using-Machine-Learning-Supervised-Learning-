@echo off
cd /d "%~dp0"
echo ============================================================
echo SpamShield - Starting All Services
echo ============================================================
echo.
echo This will open 3 terminal windows:
echo   1. ML Service (Flask) - Port 5000
echo   2. Backend API (Express) - Port 8000
echo   3. Frontend (React) - Port 3000
echo.
echo Wait for all services to start, then open:
echo   http://localhost:3000
echo.
pause

echo.
echo Opening ML Service...
start "SpamShield ML Service" cmd /k "cd ml-service && py -3 app.py"

timeout /t 5 /nobreak > nul

echo Opening Backend API...
start "SpamShield Backend" cmd /k "cd backend && npm run dev"

timeout /t 5 /nobreak > nul

echo Opening Frontend...
start "SpamShield Frontend" cmd /k "cd frontend && npm run dev"

echo.
echo ============================================================
echo All services are starting!
echo ============================================================
echo.
echo Check the 3 terminal windows that opened.
echo Once all services show "Running" or "Ready", open your browser:
echo.
echo   http://localhost:3000
echo.
echo To stop all services: Close the 3 terminal windows
echo.
pause
