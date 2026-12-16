@echo off
if "%~1"=="" (
  echo Drag a "... - AI landmarks" folder onto this file.
  pause
  exit /b
)
echo Starting the review page. Keep this window open while you review; close it when you're done.
"%~dp0.venv\Scripts\python.exe" "%~dp0landmarker.py" review "%~1"
pause
