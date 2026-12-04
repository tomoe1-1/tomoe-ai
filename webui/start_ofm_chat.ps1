# Start Tomoe chat_server (default provider=kilo, no OFM required)
$ErrorActionPreference = "Stop"
$Webui = "F:\tomoe-ai\webui"
$PyCandidates = @(
  "F:\tomoe-ai\training\vlm2b-20261025\venv\Scripts\python.exe",
  "C:\Users\12296\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe",
  "python"
)
$Python = $null
foreach ($p in $PyCandidates) {
  if ($p -eq "python") { $Python = "python"; break }
  if (Test-Path $p) { $Python = $p; break }
}
if (-not $Python) { throw "Python not found" }

$cfgPath = Join-Path $Webui "llm_config.json"
$provider = "kilo"
if (Test-Path $cfgPath) {
  try {
    $cfg = Get-Content $cfgPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($cfg.provider) { $provider = [string]$cfg.provider }
  } catch {}
}

if ($provider -eq "ofm") {
  try {
    $r = Invoke-WebRequest -Uri "http://127.0.0.1:18900/v1/models" -UseBasicParsing -TimeoutSec 3
    Write-Host "[ok] ofm reachable status=$($r.StatusCode)"
  } catch {
    Write-Host "[warn] cannot reach http://127.0.0.1:18900/v1/models — start OFM first when provider=ofm"
    Write-Host "  cd F:\dsh-our-free-model; npm run start:standalone -- --port 18900 --data-dir F:\ofm-data"
  }
} else {
  Write-Host "[info] provider=$provider — direct Kilo, OFM not required"
}

Set-Location $Webui
Write-Host "Starting chat_server on 127.0.0.1:22300 ..."
& $Python "$Webui\chat_server.py"