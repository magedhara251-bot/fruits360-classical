@echo off
cd /d "%~dp0"
echo Starting FruitLab at http://127.0.0.1:8501
echo Keep this window open while using the dashboard. Press Ctrl+C to stop.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
) else (
    python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
)
if errorlevel 1 pause
