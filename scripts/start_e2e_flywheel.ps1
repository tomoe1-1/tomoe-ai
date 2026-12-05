# Launch the Tomoe AI End-to-End Visual + Liquid-CfC scheduled training flywheel (detached, no console).
param(
    [int]$IntervalSeconds = 1800,
    [int]$Epochs = 25,
    [string]$Device = "cuda"
)
$ErrorActionPreference = "Stop"
$Workspace = Split-Path -Parent $PSScriptRoot
$PyW = Join-Path $Workspace ".stackvenv-313\Scripts\pythonw.exe"
if (-not (Test-Path $PyW)) {
    throw "Python executable not found: $PyW"
}
$ArgsList = @("-B", "-m", "e2e_policy.flywheel", "--interval", "$IntervalSeconds", "--epochs", "$Epochs", "--device", "$Device")
$Proc = Start-Process -FilePath $PyW -ArgumentList $ArgsList -WorkingDirectory $Workspace -WindowStyle Hidden -PassThru
Write-Host "Started E2E Visual+CfC flywheel daemon: PID=$($Proc.Id), interval=${IntervalSeconds}s, epochs=$Epochs, device=$Device"
