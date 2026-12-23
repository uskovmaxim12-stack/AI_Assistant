param(
    [switch]$NoShortcut
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$Owner = "uskovmaxim12-stack"
$Repository = "AI_Assistant"
$InstallRoot = Join-Path $env:LOCALAPPDATA "WserfAI"
$VersionsRoot = Join-Path $InstallRoot "versions"
$TempRoot = Join-Path $env:TEMP ("wserf-update-" + [guid]::NewGuid().ToString("N"))
$CurrentFile = Join-Path $InstallRoot "current.txt"
$PreviousVersion = $null
$NewVersion = $null
$CreatedVersion = $false

try {
    New-Item -ItemType Directory -Force -Path $VersionsRoot, $TempRoot | Out-Null
    if (Test-Path $CurrentFile) {
        $PreviousVersion = (Get-Content $CurrentFile -Raw).Trim()
    }

    Write-Host "Checking the latest Wserf AI Assistant commit..."
    $Headers = @{ "User-Agent" = "Wserf-AI-Updater"; "Accept" = "application/vnd.github+json" }
    $Commit = Invoke-RestMethod -Uri "https://api.github.com/repos/$Owner/$Repository/commits/main" -Headers $Headers
    $NewVersion = [string]$Commit.sha
    if ($NewVersion -notmatch "^[0-9a-f]{40}$") {
        throw "GitHub returned an invalid commit identifier."
    }

    $FinalVersion = Join-Path $VersionsRoot $NewVersion
    if (Test-Path (Join-Path $FinalVersion ".venv\Scripts\python.exe")) {
        Write-Host "This version is already installed: $NewVersion"
    } else {
        Write-Host "Downloading immutable commit $NewVersion ..."
        $ZipPath = Join-Path $TempRoot "source.zip"
        $ExtractPath = Join-Path $TempRoot "extract"
        Invoke-WebRequest -UseBasicParsing -Uri "https://api.github.com/repos/$Owner/$Repository/zipball/$NewVersion" -Headers $Headers -OutFile $ZipPath
        Expand-Archive -LiteralPath $ZipPath -DestinationPath $ExtractPath -Force
        $Source = Get-ChildItem -LiteralPath $ExtractPath -Directory | Select-Object -First 1
        if (-not $Source -or -not (Test-Path (Join-Path $Source.FullName "pyproject.toml")) -or -not (Test-Path (Join-Path $Source.FullName "src\wserf_ai"))) {
            throw "Downloaded archive does not contain a valid Wserf project."
        }

        if (Test-Path $FinalVersion) { Remove-Item -LiteralPath $FinalVersion -Recurse -Force }
        Move-Item -LiteralPath $Source.FullName -Destination $FinalVersion
        $CreatedVersion = $true
        $Venv = Join-Path $FinalVersion ".venv"

        if (Get-Command py -ErrorAction SilentlyContinue) {
            & py -3 -m venv $Venv
        } else {
            & python -m venv $Venv
        }
        if ($LASTEXITCODE -ne 0) {
            throw "Could not create the local Python environment."
        }

        $PythonExe = Join-Path $Venv "Scripts\python.exe"
        $PythonVersionOk = & $PythonExe -c "import sys; print(sys.version_info >= (3, 11))"
        if ($LASTEXITCODE -ne 0 -or $PythonVersionOk.Trim() -ne "True") { throw "Python 3.11 or newer is required." }
        & $PythonExe -m pip install --upgrade pip
        if ($LASTEXITCODE -ne 0) { throw "Could not prepare pip." }
        & $PythonExe -m pip install --no-deps $FinalVersion
        if ($LASTEXITCODE -ne 0) { throw "Could not install Wserf AI Assistant." }
        & $PythonExe -m compileall -q (Join-Path $FinalVersion "src")
        if ($LASTEXITCODE -ne 0) { throw "Python source validation failed." }
        & $PythonExe -m wserf_ai.cli status
        if ($LASTEXITCODE -ne 0) { throw "Runtime smoke test failed." }
        & $PythonExe -c "import tkinter; import wserf_ai.gui"
        if ($LASTEXITCODE -ne 0) { throw "Desktop interface smoke test failed." }

    }

    $Launcher = Join-Path $InstallRoot "WserfAI.cmd"
    @"
@echo off
set "INSTALL_ROOT=%LOCALAPPDATA%\WserfAI"
for /f "usebackq delims=" %%V in ("%INSTALL_ROOT%\current.txt") do set "VERSION=%%V"
if not defined VERSION (
  echo Wserf AI Assistant is not installed. Run scripts\install.ps1 first.
  exit /b 1
)
"%INSTALL_ROOT%\versions\%VERSION%\.venv\Scripts\python.exe" -m wserf_ai.gui
"@ | Set-Content -LiteralPath $Launcher -Encoding ASCII

    $PointerTemp = Join-Path $InstallRoot "current.txt.tmp"
    [System.IO.File]::WriteAllText($PointerTemp, $NewVersion, [System.Text.Encoding]::ASCII)
    if (Test-Path $CurrentFile) {
        [System.IO.File]::Replace($PointerTemp, $CurrentFile, $null)
    } else {
        Move-Item -LiteralPath $PointerTemp -Destination $CurrentFile
    }

    if (-not $NoShortcut) {
        $Desktop = [Environment]::GetFolderPath("Desktop")
        $ShortcutPath = Join-Path $Desktop "Wserf AI Assistant.lnk"
        $Shell = New-Object -ComObject WScript.Shell
        $Shortcut = $Shell.CreateShortcut($ShortcutPath)
        $Shortcut.TargetPath = $Launcher
        $Shortcut.WorkingDirectory = $InstallRoot
        $Shortcut.Description = "Wserf AI Assistant"
        $Shortcut.Save()
    }

    Write-Host ""
    Write-Host "Wserf AI Assistant is installed/updated." -ForegroundColor Green
    Write-Host "Version: $NewVersion"
    Write-Host "Launcher: $Launcher"
    Write-Host "Your local profile, knowledge base, and task history were not changed."
}
catch {
    if ($CreatedVersion -and $NewVersion -and $PreviousVersion -ne $NewVersion -and (Test-Path $FinalVersion)) {
        Remove-Item -LiteralPath $FinalVersion -Recurse -Force -ErrorAction SilentlyContinue
    }
    if ($PreviousVersion) {
        $RollbackTemp = Join-Path $InstallRoot "current.rollback.tmp"
        [System.IO.File]::WriteAllText($RollbackTemp, $PreviousVersion, [System.Text.Encoding]::ASCII)
        if (Test-Path $CurrentFile) {
            [System.IO.File]::Replace($RollbackTemp, $CurrentFile, $null)
        } else {
            Move-Item -LiteralPath $RollbackTemp -Destination $CurrentFile
        }
    } elseif (Test-Path $CurrentFile) {
        Remove-Item -LiteralPath $CurrentFile -Force
    }
    Write-Error ("Wserf update failed: " + $_.Exception.Message)
    exit 1
}
finally {
    if (Test-Path $TempRoot) {
        Remove-Item -LiteralPath $TempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
