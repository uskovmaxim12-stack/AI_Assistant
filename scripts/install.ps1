param([switch]$NoShortcut)

$ErrorActionPreference = "Stop"
$ScriptDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
& (Join-Path $ScriptDirectory "update.ps1") -NoShortcut:$NoShortcut
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
