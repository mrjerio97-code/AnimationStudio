@echo off
rem Open the independent keying studio (per-bird magenta keying, placement,
rem shadows and bridge preview export). No H3 generation is started.
cd /d "%~dp0.." || exit /b 1
cd PaperBirdsIndependent41716 || exit /b 1
"%LOCALAPPDATA%\Comfy-Desktop\ComfyUI-Installs\Krea\ComfyUI\.venv\Scripts\python.exe" -B studio.py
if errorlevel 1 pause