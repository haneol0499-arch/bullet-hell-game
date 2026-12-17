@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
  echo [설치 필요] venv 폴더가 없어요. setup.bat 을 먼저 실행해 주세요.
  pause & exit /b
)
start "" http://127.0.0.1:8765
venv\Scripts\python.exe server.py
pause
