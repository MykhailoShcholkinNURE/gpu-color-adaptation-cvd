@echo off
chcp 65001 >nul
title Перевірка алгоритмів

if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
) else (
    echo [УВАГА] Віртуальне середовище не знайдено — спершу запустіть setup.bat
    echo.
)

python verify_algorithms.py
echo.
pause
