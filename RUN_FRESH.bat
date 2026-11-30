@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title SMS Spam Detection - Final Research Evaluation
set "PY=python"
%PY% --version >nul 2>&1
if errorlevel 1 set "PY=py -3"
%PY% --version >nul 2>&1
if errorlevel 1 goto missing
set PYTHONUTF8=1
echo Final research protocol: no automatic downloads. Keep this window open.
echo Completed fitting blocks are resumed automatically from local checkpoints.
%PY% -u src\launch.py --workers 4 --fresh
set "RC=%ERRORLEVEL%"
if "%RC%"=="0" (echo Finished. Return R3_FINAL_DUAL_RESULTS_RETURN.zip.) else (echo Stopped. Return R3_FINAL_DUAL_PARTIAL_RESULTS_RETURN.zip or the log. Rerun this BAT to resume.)
pause
exit /b %RC%
:missing
echo Python not found. Use the Python environment from your successful R3 run.
pause
exit /b 1
