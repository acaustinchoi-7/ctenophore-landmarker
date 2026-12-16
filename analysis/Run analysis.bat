@echo off
rem 1) collects every landmark set from the folders listed in design.csv (in Downloads), 2) runs the R analysis, 3) opens the report
set ROOT=%USERPROFILE%\Downloads
"%~dp0..\.venv\Scripts\python.exe" "%~dp0..\landmarker.py" export --design "%~dp0design.csv" --root "%ROOT%"
if errorlevel 1 goto end
set RS=
for /d %%d in ("C:\Program Files\R\R-*") do set RS=%%d\bin\Rscript.exe
if not defined RS (echo R not found. Install R from cran.r-project.org & goto end)
"%RS%" "%~dp0analyze.R"
if exist "%~dp0results\report.html" start "" "%~dp0results\report.html"
:end
pause
