@echo off
if "%~1"=="" (
  echo Drag a folder of raw TA images onto this file.
  pause
  exit /b
)
"%~dp0.venv\Scripts\python.exe" "%~dp0landmarker.py" place "%~1"
pause
