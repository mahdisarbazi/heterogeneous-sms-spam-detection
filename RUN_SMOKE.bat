@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "PY=python"
%PY% --version >nul 2>&1
if errorlevel 1 set "PY=py -3"
set PYTHONUTF8=1
%PY% -u src\launch.py --smoke --workers 2
set "RC=%ERRORLEVEL%"
pause
exit /b %RC%
