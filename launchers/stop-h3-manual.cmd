@echo off
rem Stop the dedicated local H3 server and free port 8197.
cd /d "%~dp0.." || exit /b 1
cd tests\h3 || exit /b 1
"%LOCALAPPDATA%\Comfy-Desktop\ComfyUI-Installs\Krea\ComfyUI\.venv\Scripts\python.exe" -B manual_scene.py --stop
if errorlevel 1 pause