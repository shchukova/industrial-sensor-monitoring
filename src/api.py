"""
FastAPI REST API for Industrial Sensor Monitoring
Provides endpoints for forecasting and anomaly detection
"""

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Any
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from prometheus_client import Counter, Histogram, make_asgi_app
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Industrial Sensor Monitoring API",
    description="ML-powered forecasting and anomaly detection for utility-scale equipment",
    version="1.0.0"
)

# Prometheus metrics
prediction_counter = Counter('predictions_total', 'Total number of predictions', ['model_type'])
prediction_latency = Histogram('prediction_duration_seconds', 'Prediction latency', ['model_type'])
anomaly_counter = Counter('anomalies_detected_total', 'Total anomalies detected')

# Mount Prometheus metrics endpoint
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)


# Pydantic models for request/response validation
class SensorReading(BaseModel):
    """Single sensor reading for anomaly detection"""
    sensor_2: float = Field(..., description="Temperature sensor 2")
    sensor_3: float = Field(..., description="Temperature sensor 3")
    sensor_4: float = Field(..., description="Temperature sensor 4")
    sensor_7: float = Field(..., description="Pressure sensor 7")
    sensor_11: float = Field(..., description="Pressure sensor 11")
    sensor_15: float = Field(..., description="Temperature sensor 15")
    sensor_20: float = Field(..., description="Ratio sensor 20")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    
    class Config:
        json_schema_extra = {
            "example": {
                "sensor_2": 0.65,
                "sensor_3": 0.72,
                "sensor_4": 0.58,
                "sensor_7": 0.81,
                "sensor_11": 0.45,
                "sensor_15": 0.62,
                "sensor_20": 0.55,
                "timestamp": "2024-12-11T10:30:00"
            }
        }


class ForecastResponse(BaseModel):
    """Forecast prediction response"""
    predictions: List[Dict[str, Any]]
    model_info: Dict[str, Any]
    generated_at: str


class AnomalyResponse(BaseModel):
    """Anomaly detection response"""
    is_anomaly: bool
    anomaly_score: float
    confidence: str
    recommendation: str
    timestamp: str
    sensor_deviations: Dict[str, float]


# Global model storage
models = {}


def load_models():
    """Load trained models at startup"""
    try:
        # Load forecasting model
        forecast_path = Path('models/prophet_forecaster.pkl')
        if forecast_path.exists():
            models['forecasting'] = joblib.load(forecast_path)
            logger.info("✓ Loaded forecasting model")
        else:
            logger.warning(f"Forecasting model not found at {forecast_path}")
        
        # Load anomaly detection model
        anomaly_path = Path('models/anomaly_detector.pkl')
        if anomaly_path.exists():
            anomaly_data = joblib.load(anomaly_path)
            models['anomaly'] = anomaly_data['model']
            models['feature_columns'] = anomaly_data['feature_columns']
            logger.info("✓ Loaded anomaly detection model")
        else:
            logger.warning(f"Anomaly detection model not found at {anomaly_path}")
        
        if not models:
            logger.error("No models loaded! Train models first with train_models.py")
        
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        raise


@app.on_event("startup")
async def startup_event():
    """Load models when API starts"""
    logger.info("Starting Industrial Sensor Monitoring API...")
    load_models()
    logger.info("API ready to receive requests")


@app.get("/", tags=["Health"])
async def root():
    """Root endpoint - API information"""
    return {
        "service": "Industrial Sensor Monitoring API",
        "version": "1.0.0",
        "status": "operational",
        "models_loaded": {
            "forecasting": "forecasting" in models,
            "anomaly_detection": "anomaly" in models
        },
        "endpoints": {
            "forecast": "/forecast",
            "detect_anomaly": "/detect-anomaly",
            "health": "/health",
            "metrics": "/metrics"
        }
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint"""
    models_status = {
        "forecasting_model": "forecasting" in models,
        "anomaly_model": "anomaly" in models
    }
    
    all_healthy = all(models_status.values())
    
    return JSONResponse(
        status_code=status.HTTP_200_OK if all_healthy else status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "status": "healthy" if all_healthy else "degraded",
            "timestamp": datetime.now().isoformat(),
            "models": models_status
        }
    )


@app.post("/forecast", response_model=ForecastResponse, tags=["Forecasting"])
@prediction_latency.labels(model_type='forecasting').time()
async def forecast_sensor(
    hours: int = Field(default=24, ge=1, le=168, description="Hours to forecast (1-168)")
):
    """
    Generate sensor value forecast for next N hours
    
    - **hours**: Number of hours to forecast (default: 24, max: 168 = 1 week)
    
    Returns predictions with confidence intervals (95%)
    """
    prediction_counter.labels(model_type='forecasting').inc()
    
    if 'forecasting' not in models:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Forecasting model not available. Train model first."
        )
    
    try:
        model = models['forecasting']
        
        # Create future dataframe
        future = model.make_future_dataframe(periods=hours, freq='H')
        
        # Generate forecast
        forecast = model.predict(future)
        
        # Get only future predictions
        predictions = forecast.tail(hours)[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].to_dict('records')
        
        # Format predictions
        formatted_predictions = [
            {
                "timestamp": pred['ds'].isoformat(),
                "predicted_value": round(pred['yhat'], 4),
                "lower_bound": round(pred['yhat_lower'], 4),
                "upper_bound": round(pred['yhat_upper'], 4),
                "confidence_interval": "95%"
            }
            for pred in predictions
        ]
        
        return ForecastResponse(
            predictions=formatted_predictions,
            model_info={
                "model_type": "Prophet",
                "forecast_horizon_hours": hours,
                "confidence_level": 0.95,
                "sensor": "Temperature (sensor_2)"
            },
            generated_at=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Forecasting error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Forecasting failed: {str(e)}"
        )


@app.post("/detect-anomaly", response_model=AnomalyResponse, tags=["Anomaly Detection"])
@prediction_latency.labels(model_type='anomaly').time()
async def detect_anomaly(reading: SensorReading):
    """
    Detect if sensor reading is anomalous
    
    Analyzes multiple sensor values to identify abnormal equipment behavior.
    Lower anomaly scores indicate higher anomaly probability.
    
    Returns:
    - is_anomaly: True if reading is anomalous
    - anomaly_score: Isolation Forest score (lower = more anomalous)
    - confidence: Low/Medium/High based on score magnitude
    - recommendation: Action to take
    """
    prediction_counter.labels(model_type='anomaly').inc()
    
    if 'anomaly' not in models:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Anomaly detection model not available. Train model first."
        )
    
    try:
        model = models['anomaly']
        feature_cols = models['feature_columns']
        
        # Prepare features
        features = np.array([[
            reading.sensor_2,
            reading.sensor_3,
            reading.sensor_4,
            reading.sensor_7,
            reading.sensor_11,
            reading.sensor_15,
            reading.sensor_20
        ]])
        
        # Predict
        prediction = model.predict(features)[0]  # -1 = anomaly, 1 = normal
        score = model.score_samples(features)[0]
        
        is_anomaly = bool(prediction == -1)
        
        # Determine confidence level
        if abs(score) < 0.1:
            confidence = "Low"
        elif abs(score) < 0.2:
            confidence = "Medium"
        else:
            confidence = "High"
        
        # Generate recommendation
        if is_anomaly:
            if abs(score) > 0.3:
                recommendation = "CRITICAL: Immediate inspection required. Equipment showing severe anomalies."
            elif abs(score) > 0.2:
                recommendation = "WARNING: Schedule maintenance check. Unusual patterns detected."
            else:
                recommendation = "CAUTION: Monitor equipment closely. Minor anomaly detected."
            
            anomaly_counter.inc()
        else:
            recommendation = "Normal operation. Continue monitoring."
        
        # Calculate sensor deviations (simplified)
        expected_range = (0.3, 0.7)  # Typical normalized range
        deviations = {}
        for i, col in enumerate(feature_cols):
            value = features[0][i]
            if value < expected_range[0]:
                deviations[col] = f"Low ({value:.3f})"
            elif value > expected_range[1]:
                deviations[col] = f"High ({value:.3f})"
        
        return AnomalyResponse(
            is_anomaly=is_anomaly,
            anomaly_score=float(score),
            confidence=confidence,
            recommendation=recommendation,
            timestamp=reading.timestamp,
            sensor_deviations=deviations if deviations else {"status": "All sensors within normal range"}
        )
        
    except Exception as e:
        logger.error(f"Anomaly detection error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Anomaly detection failed: {str(e)}"
        )


@app.get("/model-info", tags=["Information"])
async def model_info():
    """Get information about loaded models"""
    info = {
        "models_loaded": len(models),
        "available_endpoints": {
            "forecasting": "forecasting" in models,
            "anomaly_detection": "anomaly" in models
        }
    }
    
    if 'forecasting' in models:
        info["forecasting_details"] = {
            "model_type": "Prophet",
            "max_forecast_hours": 168,
            "confidence_interval": "95%",
            "target_sensor": "sensor_2 (Temperature)"
        }
    
    if 'anomaly' in models:
        info["anomaly_detection_details"] = {
            "model_type": "Isolation Forest",
            "features_used": models.get('feature_columns', []),
            "detection_threshold": "Adaptive (Isolation Forest score)"
        }
    
    return info


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)