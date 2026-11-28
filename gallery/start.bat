@echo off
setlocal
cd /d "%~dp0"
if not exist node_modules\.bin\vite.cmd (
  echo Install dependencies first: npm install
  exit /b 1
)
set "VITE_HF_PROXY=0"
node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 15173 --strictPort --open
exit /b %errorlevel%
