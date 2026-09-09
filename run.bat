@echo off
chcp 65001 >nul
title Колірна адаптація — розширений режим

if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
) else (
    echo [УВАГА] Віртуальне середовище не знайдено — спершу запустіть setup.bat
    echo Спроба запуску з системним Python...
    echo.
)

python run_full.py
if errorlevel 1 (
    echo.
    echo [ПОМИЛКА] Застосунок завершився з помилкою.
    echo Запустіть діагностику:  python tools\check_env.py
    pause
)
