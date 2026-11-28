@echo off
setlocal enabledelayedexpansion

:: =======================================================================
:: ASL Sign Language Translator - Windows Batch Launcher
:: =======================================================================

title ASL Sign Language Translator

:: Move to the directory where this script is located
cd /d "%~dp0"

echo =======================================================================
echo           ASL SIGN LANGUAGE TRANSLATOR - OFFLINE SYSTEM
echo =======================================================================
echo.

:: Check if Python is installed and accessible in PATH
where python >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python was not found in your system PATH!
    echo Please install Python 3.10+ from https://www.python.org/downloads/
    echo and ensure "Add Python to PATH" is checked during installation.
    echo.
    pause
    exit /b 1
)

:: Display Python version
echo [*] Python detected:
python --version
echo.

:: Launch the standalone application runner
echo [*] Launching application runner...
python run_app.py %*

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [!] The application exited with an error code: %ERRORLEVEL%
    pause
)
