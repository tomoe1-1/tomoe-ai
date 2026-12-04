<#
.SYNOPSIS
  Tomoe AI + Tomoe Bot 统一启动与停止脚本 (Git 源码版 · Windows 10/11 x64)
#>
param(
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 22271,
    [int]$ChatPort = 22300,
    [switch]$EngineOnly,
    [switch]$OpenWebConsole,
    [switch]$NoBot,
    [switch]$Stop
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Find-Python([switch]$Windowless) {
    $venvScripts = Join-Path $Root ".stackvenv-313\Scripts"
    $cands = if ($Windowless) {
        @(
            (Join-Path $venvScripts "pythonw.exe"),
            (Join-Path $venvScripts "python.exe"),
            (Join-Path $Root "runtime\python\pythonw.exe"),
            (Join-Path $Root "runtime\python\python.exe")
        )
    } else {
        @(
            (Join-Path $venvScripts "python.exe"),
            (Join-Path $Root "runtime\python\python.exe")
        )
    }
    foreach ($c in $cands) {
        if (Test-Path $c) { return $c }
    }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

if ($Stop) {
    Write-Host "正在停止本目录启动的 Tomoe AI 与 Tomoe Bot 进程..." -ForegroundColor Cyan
    $normRoot = $Root.ToLowerInvariant()
    Get-CimInstance Win32_Process | Where-Object {
        ($_.Name -match '^(pythonw?|tomoe-bot)\.exe$') -and (
            ($_.ExecutablePath -and $_.ExecutablePath.ToLowerInvariant().StartsWith($normRoot)) -or
            ($_.CommandLine -and $_.CommandLine.ToLowerInvariant().Contains($normRoot))
        )
    } | ForEach-Object {
        try {
            Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop
            Write-Host "  已停止 PID $($_.ProcessId) ($($_.Name))" -ForegroundColor Yellow
        } catch {}
    }
    Write-Host "[OK] 停止完成。" -ForegroundColor Green
    exit 0
}

# 首次运行自动补齐本地默认配置（不覆盖用户已有配置）
$llmCfg = Join-Path $Root "webui\llm_config.json"
$llmEx  = Join-Path $Root "webui\llm_config.example.json"
if (-not (Test-Path $llmCfg) -and (Test-Path $llmEx)) {
    Copy-Item $llmEx $llmCfg
}
$oasTomoe1 = Join-Path $Root "oas_embedded\config\tomoe1.json"
$oasTpl    = Join-Path $Root "oas_embedded\config\template.json"
if (-not (Test-Path $oasTomoe1) -and (Test-Path $oasTpl)) {
    Copy-Item $oasTpl $oasTomoe1
}
$oasDeploy   = Join-Path $Root "oas_embedded\config\deploy.yaml"
$oasDeployEx = Join-Path $Root "oas_embedded\config\deploy.yaml.example"
if (-not (Test-Path $oasDeploy) -and (Test-Path $oasDeployEx)) {
    Copy-Item $oasDeployEx $oasDeploy
}
New-Item -ItemType Directory -Path (Join-Path $Root "data") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $Root "oas_embedded\log") -Force | Out-Null

$PyConsole = Find-Python
$PyHidden  = Find-Python -Windowless
if (-not $PyConsole) {
    Write-Host "[ERROR] 未找到 Python 环境。请先双击「一键安装环境.bat」创建 .stackvenv-313！" -ForegroundColor Red
    exit 1
}

$ServerPy  = Join-Path $Root "run_server.py"
$ChatPy    = Join-Path $Root "webui\chat_server.py"
$BotDir    = Join-Path $Root "bot"
$BotExe    = Join-Path $BotDir "tomoe-bot.exe"
$HealthUrl = "http://${HostAddr}:${Port}/tomoe-ai/health"
$WebUrl    = "http://${HostAddr}:${Port}/"

$env:PYTHONUTF8 = "1"
$env:TOMOE_PORT = "$Port"
$env:TOMOE_AI_HOME = $Root
$env:TOMOE_BOT_HOME = $BotDir

# 1. 启动后端控制与视觉引擎 (:22271)
$engineUp = $false
try {
    $h = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
    if ($h.status -eq "ok") { $engineUp = $true }
} catch {}

if (-not $engineUp) {
    Start-Process -FilePath $PyHidden `
        -ArgumentList @("-B", $ServerPy, "--host", $HostAddr, "--port", "$Port") `
        -WorkingDirectory $Root `
        -WindowStyle Hidden
    Write-Host "正在启动 Tomoe AI 引擎 (PP-OCRv6 + OpenCV)，首次预热约需 3~10 秒..." -ForegroundColor Cyan
    for ($i = 0; $i -lt 45; $i++) {
        Start-Sleep -Seconds 1
        try {
            $h = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
            if ($h.status -eq "ok") {
                $engineUp = $true
                Write-Host ""
                Write-Host "[OK] 引擎就绪: 端口 $Port" -ForegroundColor Green
                break
            }
        } catch {
            Write-Host -NoNewline "."
        }
    }
}

if (-not $engineUp) {
    Write-Host ""
    Write-Host "[ERROR] 引擎启动超时，请查看日志: $(Join-Path $Root 'models\server.log')" -ForegroundColor Red
    exit 1
}

# 2. 启动可选对话网关 (:22300)
if (Test-Path $ChatPy) {
    $chatUp = $false
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:${ChatPort}/health" -TimeoutSec 1
        $chatUp = $true
    } catch {}
    if (-not $chatUp) {
        Start-Process -FilePath $PyHidden `
            -ArgumentList @("-B", $ChatPy) `
            -WorkingDirectory $Root `
            -WindowStyle Hidden
    }
}

if ($OpenWebConsole -or $EngineOnly) {
    Start-Process $WebUrl
}

# 3. 启动 Tomoe Bot 桌面端
if (-not $EngineOnly -and -not $NoBot -and (Test-Path $BotExe)) {
    Write-Host "[OK] 正在打开 Tomoe Bot 桌面客户端..." -ForegroundColor Green
    Start-Process -FilePath $BotExe -WorkingDirectory $BotDir
} elseif (-not $OpenWebConsole -and -not $EngineOnly) {
    Start-Process $WebUrl
}
