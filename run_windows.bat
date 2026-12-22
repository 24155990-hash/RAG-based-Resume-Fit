@echo off
cd /d "%~dp0"
if not exist .venv py -3.11 -m venv .venv || goto :failed
.venv\Scripts\python -m pip install -r requirements.txt || goto :failed
ollama pull llama3.2:3b || goto :failed
.venv\Scripts\python -m streamlit run app.py
goto :eof
:failed
echo Setup failed. Check that Python 3.11 and Ollama are installed, then run this file again.
pause
