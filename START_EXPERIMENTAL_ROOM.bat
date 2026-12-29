@echo off
chcp 65001 >nul
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo Python 3.11+ was not found in PATH.
  echo Install Python and enable Add Python to PATH.
  pause
  exit /b 1
)
python -m experimental_agent_room.server
if errorlevel 1 (
  echo.
  echo Experimental Agent Room stopped with an error.
  pause
)
