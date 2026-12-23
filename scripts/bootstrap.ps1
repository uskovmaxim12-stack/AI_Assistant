$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$BootstrapDirectory = Join-Path $env:TEMP "WserfAI-bootstrap"
New-Item -ItemType Directory -Force -Path $BootstrapDirectory | Out-Null
$Updater = Join-Path $BootstrapDirectory "update.ps1"
$Uri = "https://raw.githubusercontent.com/uskovmaxim12-stack/AI_Assistant/main/scripts/update.ps1"

Write-Host "Downloading the Wserf AI Assistant installer..."
Invoke-WebRequest -UseBasicParsing -Uri $Uri -OutFile $Updater
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $Updater
if ($LASTEXITCODE -ne 0) {
    throw "Wserf AI Assistant installation/update failed."
}
