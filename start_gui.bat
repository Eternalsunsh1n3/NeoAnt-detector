@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
    python neoant_gui_v12.py
) else (
    py -3 neoant_gui_v12.py
)
if errorlevel 1 pause
