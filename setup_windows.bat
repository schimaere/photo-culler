@echo off
setlocal
cd /d "%~dp0"
echo === Photo Culler Einrichtung ===
echo.

where py >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=py -3"
) else (
    where python >nul 2>&1
    if %errorlevel%==0 (
        set "PY_CMD=python"
    ) else (
        echo Python 3 nicht gefunden. Versuche automatische Installation ueber winget...
        winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
        if errorlevel 1 (
            echo.
            echo Bitte Python 3.12 manuell von https://www.python.org/downloads/ installieren
            echo ^(Haken "Add python.exe to PATH" setzen^) und dieses Skript erneut starten.
            pause
            exit /b 1
        )
        set "PY_CMD=%LocalAppData%\Programs\Python\Python312\python.exe"
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo Erstelle virtuelle Python-Umgebung (.venv)...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo Fehler beim Erstellen von .venv.
        pause
        exit /b 1
    )
)

echo Installiere benoetigte Pakete...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Fehler bei der Paket-Installation.
    pause
    exit /b 1
)

echo Lade KI-Modelle herunter (einmalig ca. 26 MB)...
".venv\Scripts\python.exe" -c "from app.vision import ensure_models; print(ensure_models())"

echo.
echo Einrichtung abgeschlossen! Starte Photo Culler jetzt...
call "%~dp0start_culler.bat"
