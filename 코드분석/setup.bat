@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 코드 따기 스튜디오 설치 (약 3GB, 10~20분)
D:\Python\python.exe -m venv venv
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
venv\Scripts\python.exe -m pip install demucs librosa soundfile fastapi "uvicorn[standard]" python-multipart "yt-dlp[default]" imageio-ffmpeg deno basic-pitch
echo 설치 완료! start.bat 을 실행하세요.
pause
