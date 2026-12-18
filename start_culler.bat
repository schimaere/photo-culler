@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Photo Culler wird beim ersten Start automatisch eingerichtet...
    call "%~dp0setup_windows.bat"
    exit /b %errorlevel%
)
".venv\Scripts\python.exe" -m app.main
