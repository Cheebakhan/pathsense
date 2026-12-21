@echo off
rem Double-click to start PathSense. Extra options can follow, e.g.  PathSense.bat --sonar
cd /d "%~dp0"
".venv\Scripts\python.exe" run.py %*
pause
