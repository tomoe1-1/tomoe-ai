# page_server.exe 的隐藏启动器 — 分类器服务给统一状态协议用
# 用法:  powershell -File vision\start_page_server.ps1 [-Stop]
# 服务:  http://127.0.0.1:25071/page   (只监听本机回环)
# 环境铁律: 服务跑在训练 venv (有 torch), 绝不进 OAS toolkit 环境;
# 客户端 (trace/vision_page.py) 是 OAS 环境里的纯标准库调用。
param(
    [switch]$Stop
)
$ErrorActionPreference = "Stop"
$ws = $PSScriptRoot | Split-Path
$pyCandidates = @(
    (Join-Path $ws "runtime\python\python.exe"),
    (Join-Path $ws "training\vlm2b-20261025\venv\Scripts\python.exe"),
    (Join-Path $ws ".stackvenv-313\Scripts\python.exe"),
    (Join-Path $ws ".playvenv\Scripts\python.exe")
)
$py = $pyCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
$proc = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -like "*page_server.py*" }

if ($Stop) {
    if ($proc) {
        $proc | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
        Write-Output "page_server stopped (pid $($proc.ProcessId -join ','))"
    } else {
        Write-Output "page_server 未在运行"
    }
    exit 0
}

if ($proc) {
    Write-Output "page_server 已在运行 (pid $($proc.ProcessId -join ','))"
    exit 0
}
if (-not $py -or -not (Test-Path $py)) { Write-Output "ERROR: 找不到可用 Python"; exit 1 }
$clfPath = Join-Path $ws "vision\page_classifier.pt"
if (-not (Test-Path $clfPath)) {
    Write-Output "ERROR: 缺少 vision\page_classifier.pt (先跑 train_classifier.py)"; exit 1
}
$pageServerPy = Join-Path $ws "vision\page_server.py"
$outLog = Join-Path $ws "models\page_server.out.log"
$errLog = Join-Path $ws "models\page_server.err.log"
Start-Process -FilePath $py -ArgumentList '-B','-u',$pageServerPy `
    -WorkingDirectory $ws -WindowStyle Hidden `
    -RedirectStandardOutput $outLog `
    -RedirectStandardError  $errLog
Start-Sleep -Seconds 2
$proc = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -like "*page_server.py*" }
if ($proc) {
    # 模型加载需数秒; 真正就绪要看 models/page_server_status.json 或 /health
    Write-Output "page_server starting (pid $($proc.ProcessId)) -> http://127.0.0.1:25071/page"
    Write-Output "启用融合 (必须在启动 run_task/server 的同一个 shell 里设置):"
    Write-Output '    $env:TOMOE_VISION_PAGE_URL = "http://127.0.0.1:25071/page"'
} else {
    Write-Output "ERROR: page_server 启动失败, 看 models\page_server.err.log"
    exit 1
}
