# 파일이 바뀌면 자동으로 커밋·푸시 → Vercel 자동 배포
# 실행: powershell -ExecutionPolicy Bypass -File auto-deploy.ps1   (멈추기: Ctrl+C)
Set-Location $PSScriptRoot
Write-Host "자동 배포 감시 중... 파일을 저장하면 GitHub에 올라가고 Vercel이 배포해요. (멈추기: Ctrl+C)"
$last = ''
while ($true) {
  Start-Sleep -Seconds 3
  $s = (git diff HEAD | Out-String) + (git ls-files -o --exclude-standard | Out-String)
  if (-not $s.Trim()) { $last = ''; continue }
  if ($s -ne $last) { $last = $s; continue }   # 아직 수정 중이면 3초 더 기다림
  git add -A
  git commit -q -m "auto deploy $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
  git push -q
  if ($LASTEXITCODE -eq 0) { Write-Host "$(Get-Date -Format HH:mm:ss) 푸시 완료 - 약 1분 뒤 사이트에 반영돼요" }
  else { Write-Host "$(Get-Date -Format HH:mm:ss) 푸시 실패 - 위 오류를 확인하세요" -ForegroundColor Red }
  $last = ''
}
