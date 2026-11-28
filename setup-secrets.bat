@echo off
setlocal
cd /d "%~dp0"
set "RC=1"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Project virtual environment not found.
    goto finish
)
".venv\Scripts\python.exe" "%~dp0setup-secrets.py" %*
set "RC=%errorlevel%"
:finish
echo.
if "%RC%"=="0" (
    echo [SUCCESS] Operation completed.
) else (
    echo [ERROR] Operation failed. Exit code: %RC%
)
if "%~1"=="" pause
exit /b %RC%
