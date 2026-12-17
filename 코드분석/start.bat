@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
  echo [설치 필요] venv 폴더가 없어요. setup.bat 을 먼저 실행해 주세요.
  pause & exit /b
)
if not exist bin mkdir bin
if not exist bin\cloudflared.exe (
  echo 인터넷 주소용 프로그램^(cloudflared^) 내려받는 중...
  powershell -NoProfile -Command "Invoke-WebRequest -UseBasicParsing -Uri https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe -OutFile bin\cloudflared.exe"
)
taskkill /im cloudflared.exe /f >nul 2>&1
del tunnel.log tunnel_url.txt 2>nul
start "코드 따기 - 인터넷 주소" /min bin\cloudflared.exe tunnel --no-autoupdate --url http://127.0.0.1:8765 --logfile tunnel.log
start "" /b powershell -NoProfile -Command "for($i=0;$i -lt 60;$i++){Start-Sleep 1;$m=Select-String -Path tunnel.log -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' -ErrorAction SilentlyContinue|Select-Object -First 1;if($m){$u=$m.Matches[0].Value;Set-Content tunnel_url.txt $u;Set-Clipboard $u;Write-Host '';Write-Host ('  인터넷 주소 (클립보드에 복사됨): '+$u);Write-Host ('  비밀번호: '+(Get-Content password.txt));Write-Host '';break}}"
start "" http://127.0.0.1:8765
venv\Scripts\python.exe server.py
taskkill /im cloudflared.exe /f >nul 2>&1
pause
