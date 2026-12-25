@echo off
cd /d "%~dp0"
python service.py "%~dp0.." vl2 8765
pause
