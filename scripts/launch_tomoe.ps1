<#
.SYNOPSIS
  Tomoe AI 统一启动与停止脚本 (Windows 10/11 x64，纯后端引擎，不含 Bot)
#>
param(
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 22271,
    [int]$ChatPort = 22300,
    [switch]$OpenWebConsole,
    [switch]$Background,
    [switch]$Stop
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Find-Python([switch]$Windowless) {
    $venvScripts = Join-Path $Root ".stackvenv-313\Scripts"
    $cands = if ($Windowless) {
        @(
            (Join-Path $Root "runtime\python\pythonw.exe"),
            (Join-Path $Root "runtime\python\python.exe"),
            (Join-Path $venvScripts "pythonw.exe"),
            (Join-Path $venvScripts "python.exe")
        )
    } else {
        @(
            (Join-Path $Root "runtime\python\python.exe"),
            (Join-Path $venvScripts "python.exe")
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
    Write-Host "正在停止本目录启动的 Tomoe AI 服务进程..." -ForegroundColor Cyan
    $normRoot = $Root.ToLowerInvariant()
    Get-CimInstance Win32_Process | Where-Object {
        ($_.Name -match '^pythonw?\.exe$') -and (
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

# 0. 应用上次在线更新暂存的待切换文件（如有）
$PendingDir = Join-Path $Root "data\pending_update"
if (Test-Path $PendingDir) {
    Write-Host "[UPDATE] 检测到待完成的更新文件，正在安全切换..." -ForegroundColor Cyan
    Get-ChildItem -Path $PendingDir -Recurse -File | Where-Object { $_.Name -ne "_pending_meta.json" } | ForEach-Object {
        $rel = $_.FullName.Substring($PendingDir.Length).TrimStart('\','/')
        $dst = Join-Path $Root $rel
        $dstParent = Split-Path -Parent $dst
        if (-not (Test-Path $dstParent)) { New-Item -ItemType Directory -Path $dstParent -Force | Out-Null }
        Copy-Item -Path $_.FullName -Destination $dst -Force
    }
    Remove-Item -Path $PendingDir -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host "[UPDATE] 更新切换完成！" -ForegroundColor Green
}

# 首次运行自动补齐本地默认配置（不覆盖用户已有配置）
$llmCfg = Join-Path $Root "webui\llm_config.json"
$llmEx  = Join-Path $Root "webui\llm_config.example.json"
if (-not (Test-Path $llmCfg) -and (Test-Path $llmEx)) {
    Copy-Item $llmEx $llmCfg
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
    Write-Host "[ERROR] 未找到 Python 环境。请先双击「一键安装环境.bat」创建 .stackvenv-313，或使用自带 runtime\\python 的绿色便携包！" -ForegroundColor Red
    exit 1
}

$ServerPy  = Join-Path $Root "run_server.py"
$ChatPy    = Join-Path $Root "webui\chat_server.py"
$HealthUrl = "http://${HostAddr}:${Port}/tomoe-ai/health"
$WebUrl    = "http://${HostAddr}:${Port}/"

$env:PYTHONUTF8 = "1"
$env:TOMOE_PORT = "$Port"
$env:TOMOE_AI_HOME = $Root
if (Test-Path (Join-Path $Root "runtime\python\python.exe")) {
    $env:PYTHONHOME = ""
    $env:PYTHONPATH = ""
}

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
                Write-Host "[OK] 引擎就绪: $WebUrl" -ForegroundColor Green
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

# 2. 启动对话网关 (:22300)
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

if ($OpenWebConsole -and -not $Background) {
    Start-Process $WebUrl
}
