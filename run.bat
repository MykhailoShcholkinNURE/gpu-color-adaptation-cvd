@echo off
chcp 65001 >nul
title Система адаптації зображень для людей з CVD

if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
) else (
    echo [УВАГА] Віртуальне середовище не знайдено — спершу запустіть setup.bat
    echo Спроба запуску з системним Python...
    echo.
)

python gui_app_comparison.py
if errorlevel 1 (
    echo.
    echo [ПОМИЛКА] Застосунок завершився з помилкою.
    echo Запустіть діагностику:  python check_env.py
    pause
)
