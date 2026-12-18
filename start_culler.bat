@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo First-time launch detected. Running setup...
    call "%~dp0setup_windows.bat"
    exit /b %errorlevel%
)
".venv\Scripts\python.exe" -m app.main
