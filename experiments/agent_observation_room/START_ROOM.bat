@echo off
chcp 65001 >nul
cd /d "%~dp0\..\.."
where python >nul 2>nul
if errorlevel 1 (
  echo Python 3.11+ не найден в PATH.
  pause
  exit /b 1
)
python -m experiments.agent_observation_room.server
if errorlevel 1 (
  echo.
  echo Комната остановлена из-за ошибки.
  pause
)
