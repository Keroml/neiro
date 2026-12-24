@echo off
setlocal
cd /d "%~dp0"
set "exe=.venv_paddle\Scripts\python.exe"
if exist "%exe%" goto run
if exist python.local set /p exe=<python.local
if not exist "%exe%" goto setup
:run
"%exe%" main.py
if errorlevel 1 pause
exit /b
:setup
call START.bat
