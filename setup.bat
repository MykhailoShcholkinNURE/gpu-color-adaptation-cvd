@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
title Встановлення - Система адаптації зображень для людей з CVD

echo ============================================================
echo   Встановлення залежностей
echo ============================================================
echo.

rem ---------- 1. Перевірка Python ----------
python --version >nul 2>&1
if errorlevel 1 (
    echo [ПОМИЛКА] Python не знайдено в PATH.
    echo Встановіть Python 3.10-3.12 з python.org
    echo ВАЖЛИВО: позначте "Add Python to PATH" під час встановлення.
    pause
    exit /b 1
)
for /f "tokens=2" %%v in ('python --version 2^>^&1') do set PYVER=%%v
echo [OK] Python !PYVER!
echo.

rem ---------- 2. Віртуальне середовище ----------
if not exist ".venv\" (
    echo Створення віртуального середовища .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ПОМИЛКА] Не вдалося створити .venv
        pause
        exit /b 1
    )
)
call .venv\Scripts\activate.bat
echo [OK] Віртуальне середовище активоване
echo.

rem ---------- 3. Базові пакети ----------
echo Оновлення pip ...
python -m pip install --upgrade pip --quiet
echo Встановлення обов'язкових пакетів ...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ПОМИЛКА] Не вдалося встановити базові залежності.
    pause
    exit /b 1
)
echo [OK] Базові пакети встановлено
echo.

rem ---------- 4. GPU: CuPy + бібліотеки CUDA ----------
rem Винесено в окремий скрипт: замало підібрати пакет CuPy під версію
rem CUDA — треба ще доставити самі бібліотеки CUDA, яких у пакеті CuPy
rem немає (інакше буде помилка "Failure finding curand*.dll").
python install_gpu.py
if errorlevel 1 (
    echo.
    echo [i] GPU-прискорення не налаштовано — працюватимемо на CPU.
) else (
    python -m pip install numba --quiet
)

echo.
echo ------------------------------------------------------------
echo   Перевірка встановлення
echo ------------------------------------------------------------
python check_env.py
echo.
echo ============================================================
echo   Готово. Запуск:  run.bat
echo ============================================================
pause
