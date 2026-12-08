@echo off
REM Launch the writer-identification demo without relying on PATH.
cd /d "%~dp0"
python -m streamlit run app.py
pause
