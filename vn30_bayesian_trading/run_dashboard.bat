@echo off
cd /d %~dp0
set PYTHONIOENCODING=utf-8
streamlit run app.py
pause
