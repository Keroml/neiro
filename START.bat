@echo off
setlocal
cd /d "%~dp0"
if exist ".venv_paddle\Scripts\python.exe" goto install
py -3.11 -m venv .venv_paddle
if errorlevel 1 goto failed
:install
if exist ".venv_paddle\marking_ocr-ready" goto run
".venv_paddle\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv_paddle\Scripts\python.exe" -m pip check
if errorlevel 1 goto failed
echo ready > ".venv_paddle\marking_ocr-ready"
:run
".venv_paddle\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8521 --browser.gatherUsageStats false
if errorlevel 1 goto failed
exit /b 0
:failed
echo Check Python 3.11 x64, Python Launcher and Internet connection.
pause
exit /b 1
