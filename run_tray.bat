@echo off
chcp 65001 >nul
title Колірна адаптація — простий режим

if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" run_tray.py
) else (
    start "" pythonw run_tray.py
)
