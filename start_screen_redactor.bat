@echo off
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python wurde nicht gefunden. Bitte Python 3.10 oder neuer installieren: https://www.python.org/downloads/
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Lege eigene Python-Umgebung an ^(.venv^) ...
    python -m venv .venv
    if errorlevel 1 goto :fail
)

echo [2/3] Pruefe Pakete ...
".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :fail
".venv\Scripts\python.exe" -c "import onnxruntime as o, sys; sys.exit(0 if 'DmlExecutionProvider' in o.get_available_providers() else 1)" >nul 2>nul
if errorlevel 1 (
    echo        Repariere ONNX Runtime ^(CPU-Version hatte DirectML ueberschrieben^) ...
    ".venv\Scripts\python.exe" -m pip uninstall -y -q onnxruntime >nul 2>nul
    ".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check --force-reinstall --no-deps onnxruntime-directml==1.24.4
    if errorlevel 1 goto :fail
)

echo [3/3] Starte ScreenRedactor ...
".venv\Scripts\python.exe" realtime_screen_redactor_virtualcam.py
if errorlevel 1 (
    echo.
    echo Das Programm wurde mit einem Fehler beendet, siehe Meldung oben.
    pause
)
exit /b 0

:fail
echo.
echo FEHLER bei der Einrichtung, siehe Meldung oben.
pause
exit /b 1
