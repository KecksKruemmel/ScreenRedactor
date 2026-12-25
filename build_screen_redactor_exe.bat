@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Bitte zuerst start_screen_redactor.bat einmal ausfuehren, das richtet die Umgebung ein.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check pyinstaller
if errorlevel 1 goto :fail

".venv\Scripts\python.exe" -m PyInstaller ^
  --noconfirm ^
  --clean ^
  --onedir ^
  --windowed ^
  --name ScreenRedactor ^
  --collect-all rapidocr ^
  --collect-all onnxruntime ^
  --collect-all customtkinter ^
  --collect-all pyvirtualcam ^
  --collect-submodules mss ^
  --collect-submodules cv2 ^
  --hidden-import ocr_engine ^
  --hidden-import redactor_core ^
  --add-data "geraet.png;." --add-data "sprachen.txt;." ^
  realtime_screen_redactor_virtualcam.py
if errorlevel 1 goto :fail

echo.
echo Fertig: %CD%\dist\ScreenRedactor\ScreenRedactor.exe
pause
exit /b 0

:fail
echo.
echo Build fehlgeschlagen.
pause
exit /b 1
