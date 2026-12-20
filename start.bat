@echo off
rem Windows: double-click, or "start.bat eval" / "start.bat stop". Runs start.sh inside WSL2
rem (installs WSL2 + Ubuntu 24.04 and Docker there if missing). Details: README.md, Quick start.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start-windows.ps1" %*
