@echo off
rem Generate a magenta-screen two-shot with MiniMax H3 Ref2VA.
rem Run from the repo root. Close ComfyUI Desktop first to free GPU memory.
cd /d "%~dp0.." || exit /b 1
cd PaperBirdsAnimatic || exit /b 1
"%LOCALAPPDATA%\Comfy-Desktop\ComfyUI-Installs\Krea\ComfyUI\.venv\Scripts\python.exe" -B -u scene002_magenta_41716.py
if errorlevel 1 echo Check the script output above for the failed step.
pause