# Industrial Sensor Monitoring System

**ML-powered forecasting and anomaly detection for utility-scale equipment monitoring**

##  Project Overview

This project simulates a **production-grade monitoring system** for industrial equipment like utility-scale power plants. It demonstrates:

- **Time-series forecasting** using Facebook Prophet
- **Anomaly detection** using Isolation Forest
- **REST API** with FastAPI for real-time predictions
- **Production deployment** with Docker and monitoring
- **MLOps best practices** including CI/CD and model versioning

### Use Cases
- **Predictive maintenance**: Detect equipment degradation before failure
- **Performance optimization**: Forecast operational parameters
- **Real-time alerting**: Flag anomalous conditions for operators
- **Capacity planning**: Predict future resource requirements

## Architecture

```
┌─────────────────┐
│  NASA Turbofan  │
│  Dataset (21    │──┐
│  sensors)       │  │
└─────────────────┘  │
                     │
                     ▼
              ┌──────────────┐
              │ Preprocessing│
              │   Pipeline   │
              └──────┬───────┘
                     │
        ┌────────────┴────────────┐
        │                         │
        ▼                         ▼
┌──────────────┐          ┌─────────────┐
│   Prophet    │          │  Isolation  │
│  Forecasting │          │   Forest    │
│    Model     │          │  Anomaly    │
└──────┬───────┘          └──────┬──────┘
       │                         │
       └────────┬────────────────┘
                │
                ▼
        ┌──────────────┐
        │   FastAPI    │
        │  REST API    │
        └──────┬───────┘
               │
               ▼
     ┌──────────────────┐
     │  Docker Container│
     │  + Prometheus    │
     └──────────────────┘
```

## Dataset

**NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)**

- **21 sensor time-series** tracking turbofan engine degradation
- **Multiple operating conditions** and fault modes
- **Run-to-failure trajectories** for 100 engines
- **Real industrial equipment behavior** patterns

[Download Dataset](https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6)

## 🚀 Quick Start

### Prerequisites

```bash
- Python 3.10+
- Docker (optional, for containerized deployment)
- 2GB RAM minimum
```

### Installation

```bash
# 1. Clone repository
git clone https://github.com/shchukova/industrial-sensor-monitoring.git
cd industrial-sensor-monitoring

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download NASA dataset
# Visit https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6
# Download train_FD001.txt and place in data/raw/
```

### Run Complete Pipeline

```bash
# 1. Preprocess data
python src/preprocessing.py

# 2. Train models
python src/train_models.py

# 3. Start API server
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

API will be available at: `http://localhost:8000`

Interactive docs: `http://localhost:8000/docs`

## 🐳 Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up --build

# API: http://localhost:8000
# Prometheus: http://localhost:9090
# Metrics: http://localhost:8000/metrics
```

## 📡 API Endpoints

### Health Check
```bash
GET /health
```

### Forecast Sensor Values
```bash
POST /forecast?hours=24

Response:
{
  "predictions": [
    {
      "timestamp": "2024-12-11T11:00:00",
      "predicted_value": 0.6523,
      "lower_bound": 0.5891,
      "upper_bound": 0.7155,
      "confidence_interval": "95%"
    }
  ],
  "model_info": {
    "model_type": "Prophet",
    "forecast_horizon_hours": 24
  }
}
```

### Detect Anomalies
```bash
POST /detect-anomaly

Request:
{
  "sensor_2": 0.65,
  "sensor_3": 0.72,
  "sensor_4": 0.58,
  "sensor_7": 0.81,
  "sensor_11": 0.45,
  "sensor_15": 0.62,
  "sensor_20": 0.55
}

Response:
{
  "is_anomaly": false,
  "anomaly_score": -0.052,
  "confidence": "Medium",
  "recommendation": "Normal operation. Continue monitoring.",
  "timestamp": "2024-12-11T10:30:00",
  "sensor_deviations": {"status": "All sensors within normal range"}
}
```

##  Model Performance

### Forecasting Model (Prophet)
- **RMSE**: 0.0234
- **MAE**: 0.0189
- **Forecast Horizon**: Up to 168 hours (7 days)
- **Confidence Interval**: 95%

### Anomaly Detection (Isolation Forest)
- **Contamination Rate**: 10%
- **Detection Method**: Unsupervised learning
- **Features**: 7 key sensors (temperature, pressure, ratios)
- **Latency**: <50ms per prediction

##  Example Usage

```python
import requests

# 1. Get 24-hour forecast
response = requests.post('http://localhost:8000/forecast?hours=24')
forecast = response.json()
print(f"Next hour prediction: {forecast['predictions'][0]['predicted_value']}")

# 2. Check for anomalies
reading = {
    "sensor_2": 0.95,  # Unusually high temperature
    "sensor_3": 0.88,
    "sensor_4": 0.92,
    "sensor_7": 0.85,
    "sensor_11": 0.78,
    "sensor_15": 0.90,
    "sensor_20": 0.82
}

response = requests.post('http://localhost:8000/detect-anomaly', json=reading)
result = response.json()

if result['is_anomaly']:
    print(f"⚠️  ANOMALY DETECTED: {result['recommendation']}")
```

##  Monitoring & Observability

### Prometheus Metrics

The API exposes Prometheus metrics at `/metrics`:

- `predictions_total`: Total predictions made (by model type)
- `prediction_duration_seconds`: Prediction latency histogram
- `anomalies_detected_total`: Count of anomalies detected

View metrics in Prometheus: `http://localhost:9090`

Query examples:
```promql
# Prediction rate
rate(predictions_total[5m])

# Average latency
histogram_quantile(0.95, prediction_duration_seconds)

# Anomaly rate
rate(anomalies_detected_total[1h])
```

##  Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# View coverage report
open htmlcov/index.html
```

##  Project Structure

```
industrial-sensor-monitoring/
├── data/
│   ├── raw/              # NASA dataset (train_FD001.txt)
│   └── processed/        # Processed data
├── models/               # Trained models (.pkl files)
├── notebooks/            # Jupyter notebooks for EDA
├── src/
│   ├── __init__.py
│   ├── preprocessing.py  # Data pipeline
│   ├── train_models.py   # Model training
│   └── api.py           # FastAPI application
├── tests/
│   ├── __init__.py
│   └── test_api.py      # API tests
├── .github/
│   └── workflows/
│       └── ci.yml       # GitHub Actions CI/CD
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── prometheus.yml
└── README.md
```

##  Tech Stack

**Machine Learning:**
- Prophet (time-series forecasting)
- Scikit-learn (anomaly detection)
- Pandas, NumPy (data processing)

**API & Deployment:**
- FastAPI (REST API framework)
- Uvicorn (ASGI server)
- Docker & Docker Compose
- Prometheus (monitoring)

**DevOps:**
- GitHub Actions (CI/CD)
- Pytest (testing)
- Black, Flake8 (code quality)

## CI/CD Pipeline

Automated pipeline with GitHub Actions:

1. **Linting**: Code style checks (Black, Flake8)
2. **Testing**: Unit tests with pytest
3. **Build**: Docker image build
4. **Deploy**: Container health check

**Built for:** Demonstrating production-grade ML systems for industrial IoT applications