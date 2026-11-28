@echo off
cd /d "%~dp0"
node deploy.mjs %*
set "RC=%errorlevel%"
if "%~1"=="" pause
exit /b %RC%
