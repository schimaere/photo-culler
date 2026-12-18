@echo off
setlocal
cd /d "%~dp0"
echo === Photo Culler Setup ===
echo.

where py >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=py -3"
) else (
    where python >nul 2>&1
    if %errorlevel%==0 (
        set "PY_CMD=python"
    ) else (
        echo Python 3 not found. Installing Python 3.12 via winget...
        winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
        if errorlevel 1 (
            echo.
            echo Please install Python 3.12 manually from https://www.python.org/downloads/
            echo ^(check "Add python.exe to PATH"^) and run this script again.
            pause
            exit /b 1
        )
        set "PY_CMD=%LocalAppData%\Programs\Python\Python312\python.exe"
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating Python virtual environment (.venv)...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo Failed to create .venv.
        pause
        exit /b 1
    )
)

echo Installing required packages...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Package installation failed.
    pause
    exit /b 1
)

echo Downloading local AI models (~26 MB, one-time)...
".venv\Scripts\python.exe" -c "from app.vision import ensure_models; print(ensure_models())"

echo.
echo Setup complete! Starting Photo Culler...
call "%~dp0start_culler.bat"
