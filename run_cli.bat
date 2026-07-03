@echo off
cd /d "%~dp0"

echo Activating virtual environment...
call .venv\Scripts\activate

echo Starting final CLI demo...
python .\scripts\28_interactive_attendance_cli_asr_ecapa.py

pause