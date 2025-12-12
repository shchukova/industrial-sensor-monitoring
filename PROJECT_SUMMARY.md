# Industrial Sensor Monitoring Project - Complete Implementation Guide

## Project Checklist

### Phase 1: Setup (Completed)
- [x] Project structure created
- [x] Dependencies defined (requirements.txt)
- [x] Docker configuration
- [x] CI/CD pipeline (GitHub Actions)
- [x] Testing framework

### Phase 2: Data Pipeline (Completed)
- [x] Data preprocessing module
- [x] Feature engineering
- [x] Rolling window calculations
- [x] RUL (Remaining Useful Life) calculation
- [x] Sample data generator (for testing without NASA dataset)

### Phase 3: Model Development (Completed)
- [x] Prophet forecasting model
- [x] Isolation Forest anomaly detection
- [x] Model training pipeline
- [x] Performance evaluation
- [x] Model persistence (joblib)

### Phase 4: API Development (Completed)
- [x] FastAPI REST endpoints
- [x] Request/response validation (Pydantic)
- [x] Error handling
- [x] Prometheus metrics integration
- [x] Health check endpoints

### Phase 5: Deployment (Completed)
- [x] Dockerfile
- [x] Docker Compose configuration
- [x] Prometheus monitoring setup
- [x] Quick start scripts (bash + Windows)

### Phase 6: Documentation (Completed)
- [x] Comprehensive README
- [x] API documentation
- [x] EDA Jupyter notebook
- [x] Code comments

## Quick Start (3 Commands)

```bash
# 1. Generate sample data (or download NASA dataset)
python scripts/generate_sample_data.py

# 2. Run complete pipeline
./quickstart.sh  # Linux/Mac
# OR
quickstart.bat   # Windows

# 3. Access API
curl http://localhost:8000/docs
```

## 📁 Complete File Structure

```
industrial-sensor-monitoring/
│
├── README.md                      Main documentation
├── PROJECT_SUMMARY.md             This file
├── requirements.txt               Dependencies
├── Dockerfile                     Container build
├── Docker-compose.yml             Multi-container setup
├── prometheus.yml                 Monitoring config
├── .gitignore                     Git ignore rules
├── quickstart.sh                  Linux/Mac setup script
├── quickstart.bat                 Windows setup script
│
├── 📂 data/
│   ├── 📂 raw/                       NASA dataset (train_FD001.txt)
│   └── 📂 processed/                 Processed data (turbofan_processed.csv)
│
├── 📂 models/                        Trained models
│   ├── prophet_forecaster.pkl        Forecasting model
│   ├── anomaly_detector.pkl          Anomaly detection model
│   ├── forecast_plot.png             Visualization
│   └── anomaly_analysis.png          Visualization
│
├── 📂 notebooks/
│   └── 01_exploratory_analysis.py    EDA notebook (convert to .ipynb)
│
├── 📂 src/                           Source code
│   ├── __init__.py
│   ├── preprocessing.py           Data pipeline
│   ├── train_models.py            Model training
│   └── api.py                     FastAPI application
│
├── 📂 scripts/
│   └── generate_sample_data.py    Sample data generator
│
├── 📂 tests/                         Unit tests
│   ├── __init__.py
│   └── test_api.py
│
└── 📂 .github/
    └── workflows/
        └── ci.yml                    CI/CD pipeline
```

##  Key Features Implemented

### 1. **Time-Series Forecasting**
- **Model**: Facebook Prophet
- **Capability**: Predict sensor values 1-168 hours ahead
- **Output**: Point predictions with 95% confidence intervals
- **Use Case**: Anticipate equipment performance

### 2. **Anomaly Detection**
- **Model**: Isolation Forest (unsupervised)
- **Features**: 7 key sensors (temperature, pressure, ratios)
- **Output**: Binary classification + anomaly score + recommendations
- **Use Case**: Early warning system for equipment issues

### 3. **Production-Ready API**
- **Framework**: FastAPI with async support
- **Endpoints**: 
  - `GET /health` - Service health
  - `POST /forecast?hours=N` - Generate forecasts
  - `POST /detect-anomaly` - Check readings
  - `GET /metrics` - Prometheus metrics
  - `GET /docs` - Interactive API docs

### 4. **Monitoring & Observability**
- **Prometheus Metrics**:
  - `predictions_total` - Request counter
  - `prediction_duration_seconds` - Latency histogram
  - `anomalies_detected_total` - Anomaly counter
- **Health Checks**: Automated container health monitoring
- **Logging**: Structured logging with timestamps

### 5. **DevOps Best Practices**
- **Docker**: Multi-stage builds, non-root user, health checks
- **CI/CD**: Automated testing, linting, building
- **Testing**: Unit tests with pytest
- **Code Quality**: Black formatting, Flake8 linting

##  Model Performance

### Forecasting Model
```
Model:      Facebook Prophet
RMSE:       ~0.02-0.04 (normalized scale)
MAE:        ~0.01-0.03
Horizon:    Up to 168 hours (7 days)
Confidence: 95% prediction intervals
Latency:    <100ms per prediction
```

### Anomaly Detection
```
Model:           Isolation Forest
Contamination:   10% (configurable)
Features:        7 sensors
Precision:       High (few false positives)
Recall:          Good (catches degradation)
Latency:         <50ms per check
```

##  Technology Stack

| Category | Technologies |
|----------|-------------|
| **ML/Data** | Prophet, Scikit-learn, Pandas, NumPy |
| **API** | FastAPI, Uvicorn, Pydantic |
| **Deployment** | Docker, Docker Compose |
| **Monitoring** | Prometheus |
| **Testing** | Pytest, HTTPx |
| **DevOps** | GitHub Actions |
| **Visualization** | Matplotlib, Seaborn |

##  Usage Examples

### 1. Get 24-Hour Forecast
```bash
curl -X POST "http://localhost:8000/forecast?hours=24"
```

```python
import requests

response = requests.post('http://localhost:8000/forecast?hours=24')
forecast = response.json()

for pred in forecast['predictions'][:3]:
    print(f"{pred['timestamp']}: {pred['predicted_value']:.4f} "
          f"({pred['lower_bound']:.4f} - {pred['upper_bound']:.4f})")
```

### 2. Check for Anomalies
```bash
curl -X POST "http://localhost:8000/detect-anomaly" \
  -H "Content-Type: application/json" \
  -d '{
    "sensor_2": 0.85,
    "sensor_3": 0.82,
    "sensor_4": 0.78,
    "sensor_7": 0.90,
    "sensor_11": 0.75,
    "sensor_15": 0.88,
    "sensor_20": 0.80
  }'
```

```python
import requests

reading = {
    "sensor_2": 0.85,
    "sensor_3": 0.82,
    "sensor_4": 0.78,
    "sensor_7": 0.90,
    "sensor_11": 0.75,
    "sensor_15": 0.88,
    "sensor_20": 0.80
}

response = requests.post('http://localhost:8000/detect-anomaly', json=reading)
result = response.json()

if result['is_anomaly']:
    print(f"ANOMALY DETECTED!")
    print(f"Score: {result['anomaly_score']:.4f}")
    print(f"Action: {result['recommendation']}")
else:
    print("✓ Normal operation")
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Test specific endpoint
pytest tests/test_api.py::TestForecastingEndpoint -v
```

## 🐳 Docker Usage

```bash
# Build and run with Docker Compose
docker-compose up --build

# Run API only
docker build -t sensor-api .
docker run -p 8000:8000 sensor-api

# View Prometheus metrics
docker-compose up -d
# Access: http://localhost:9090
```

## 📝 Customization Guide

### Change Forecast Horizon
```python
# In src/api.py
@app.post("/forecast")
async def forecast_sensor(
    hours: int = Field(default=48, ge=1, le=336)  # Change max to 2 weeks
):
```

### Adjust Anomaly Sensitivity
```python
# In src/train_models.py
model = IsolationForest(
    contamination=0.05,  # Change from 0.10 to 0.05 (more sensitive)
    ...
)
```

### Add New Sensors
```python
# In src/preprocessing.py
feature_cols = ['sensor_2', 'sensor_3', 'sensor_NEW']  # Add your sensor
```

## 🎓 Learning Outcomes

This project demonstrates:

1.  **Time-series ML**: Forecasting and anomaly detection
2.  **Data Engineering**: ETL pipelines, feature engineering
3.  **API Development**: RESTful design, validation, error handling
4.  **MLOps**: Model versioning, monitoring, deployment
5.  **DevOps**: Containerization, CI/CD, infrastructure as code
6.  **Production Practices**: Testing, logging, health checks, metrics



```bash
# 1. Initialize git
git init
git add .
git commit -m "Initial commit: Industrial sensor monitoring system"

# 2. Create GitHub repo
# Visit github.com/new

# 3. Push to GitHub
git remote add origin https://github.com/shchukova/industrial-sensor-monitoring.git
git branch -M main
git push -u origin main

# 4. Add topics
# On GitHub: Add topics: machine-learning, time-series, fastapi, docker, mlops
```

##  Support

For questions or issues:
1. Check the README.md
2. Review API docs at `/docs`
3. Check logs: `docker-compose logs -f`
4. Run tests: `pytest tests/ -v`

---

**Project Status**: Production-Ready

**Estimated Build Time**: 2-3 days (16-20 hours)

**Difficulty**: Intermediate

**Best For**: ML Engineering, Data Engineering, MLOps roles

**Key Differentiator**: Production deployment + monitoring, not just notebooks