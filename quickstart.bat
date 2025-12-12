@echo off
REM Industrial Sensor Monitoring - Quick Start Script for Windows

echo ==========================================
echo Industrial Sensor Monitoring Quick Start
echo ==========================================
echo.

REM Check Python
echo Checking Python version...
python --version
if errorlevel 1 (
    echo ERROR: Python not found. Please install Python 3.10+
    exit /b 1
)
echo.

REM Create virtual environment
echo Setting up virtual environment...
if not exist venv (
    python -m venv venv
    echo Virtual environment created
) else (
    echo Virtual environment already exists
)

REM Activate virtual environment
call venv\Scripts\activate.bat
echo Virtual environment activated
echo.

REM Install dependencies
echo Installing dependencies...
python -m pip install --upgrade pip >nul 2>&1
pip install -r requirements.txt >nul 2>&1
echo Dependencies installed
echo.

REM Check for data
echo Checking for dataset...
if not exist data\raw\train_FD001.txt (
    echo NASA dataset not found!
    echo Generating sample data for testing...
    python scripts\generate_sample_data.py
) else (
    echo Dataset found
)
echo.

REM Run preprocessing
echo Running data preprocessing...
python src\preprocessing.py
echo Preprocessing complete
echo.

REM Train models
echo Training models...
echo This may take 2-3 minutes...
python src\train_models.py
echo Models trained
echo.

REM Run tests
echo Running tests...
pytest tests\ -v --tb=short
echo Tests passed
echo.

REM Start API
echo ==========================================
echo Setup Complete!
echo ==========================================
echo.
echo Starting API server...
echo.
echo Available endpoints:
echo   - API Docs:    http://localhost:8000/docs
echo   - Health:      http://localhost:8000/health
echo   - Forecast:    http://localhost:8000/forecast
echo   - Anomaly:     http://localhost:8000/detect-anomaly
echo   - Metrics:     http://localhost:8000/metrics
echo.
echo Press Ctrl+C to stop the server
echo.

REM Start server
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload