@echo off
cd /d "%~dp0"

echo Activating virtual environment...
call .venv\Scripts\activate

echo Starting Streamlit final app...
streamlit run app_streamlit_asr_ecapa.py

pause