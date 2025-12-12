"""
Train forecasting and anomaly detection models
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from prophet import Prophet
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns


class ModelTrainer:
    """Train and evaluate time-series models"""
    
    def __init__(self, data_path='data/processed/turbofan_processed.csv'):
        self.data_path = data_path
        self.df = pd.read_csv(data_path)
        self.models = {}
        
    def train_forecasting_model(self, unit_id=1, test_size=0.2):
        """
        Train Prophet forecasting model for a single engine
        """
        print(f"\n{'='*60}")
        print(f"Training Forecasting Model (Unit {unit_id})")
        print(f"{'='*60}")
        
        # Get data for specific unit
        unit_data = self.df[self.df['unit_id'] == unit_id].copy()
        
        # Prepare for Prophet (needs 'ds' and 'y' columns)
        prophet_df = pd.DataFrame({
            'ds': pd.date_range(start='2020-01-01', periods=len(unit_data), freq='H'),
            'y': unit_data['sensor_2'].values  # Using temperature sensor
        })
        
        # Train/test split
        split_idx = int(len(prophet_df) * (1 - test_size))
        train_df = prophet_df[:split_idx]
        test_df = prophet_df[split_idx:]
        
        print(f"Training samples: {len(train_df)}, Test samples: {len(test_df)}")
        
        # Train Prophet model
        model = Prophet(
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=True,
            seasonality_mode='multiplicative',
            interval_width=0.95,
            changepoint_prior_scale=0.05
        )
        
        print("Training Prophet model...")
        model.fit(train_df)
        
        # Make predictions on test set
        future = model.make_future_dataframe(periods=len(test_df), freq='H')
        forecast = model.predict(future)
        
        # Evaluate
        test_predictions = forecast.iloc[split_idx:]['yhat'].values
        test_actual = test_df['y'].values
        
        rmse = np.sqrt(mean_squared_error(test_actual, test_predictions))
        mae = mean_absolute_error(test_actual, test_predictions)
        
        print(f"\n✓ Model Performance:")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        
        # Save model
        model_path = Path('models/prophet_forecaster.pkl')
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        print(f"✓ Model saved to {model_path}")
        
        self.models['forecasting'] = model
        
        # Plot results
        self._plot_forecast(model, forecast, train_df, test_df)
        
        return model, {'rmse': rmse, 'mae': mae}
    
    def train_anomaly_detector(self, contamination=0.1):
        """
        Train Isolation Forest for anomaly detection
        """
        print(f"\n{'='*60}")
        print("Training Anomaly Detection Model")
        print(f"{'='*60}")
        
        # Select features
        feature_cols = ['sensor_2', 'sensor_3', 'sensor_4', 'sensor_7',
                       'sensor_11', 'sensor_15', 'sensor_20']
        
        X = self.df[feature_cols].values
        
        print(f"Training samples: {len(X)}")
        print(f"Features: {len(feature_cols)}")
        print(f"Expected anomaly rate: {contamination*100:.1f}%")
        
        # Train Isolation Forest
        model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100,
            max_samples='auto',
            max_features=1.0
        )
        
        print("Training Isolation Forest...")
        predictions = model.fit_predict(X)
        anomaly_scores = model.score_samples(X)
        
        # Add predictions to dataframe
        self.df['anomaly'] = predictions
        self.df['anomaly_score'] = anomaly_scores
        
        # Statistics
        n_anomalies = (predictions == -1).sum()
        anomaly_rate = n_anomalies / len(predictions) * 100
        
        print(f"\n✓ Detection Results:")
        print(f"  Total anomalies detected: {n_anomalies}")
        print(f"  Anomaly rate: {anomaly_rate:.2f}%")
        print(f"  Score range: [{anomaly_scores.min():.3f}, {anomaly_scores.max():.3f}]")
        
        # Analyze anomalies by RUL
        anomaly_df = self.df[self.df['anomaly'] == -1]
        print(f"\n  Anomalies by RUL:")
        print(f"    Mean RUL: {anomaly_df['rul'].mean():.1f}")
        print(f"    Median RUL: {anomaly_df['rul'].median():.1f}")
        print(f"    (Lower RUL = closer to failure)")
        
        # Save model
        model_path = Path('models/anomaly_detector.pkl')
        joblib.dump({
            'model': model,
            'feature_columns': feature_cols
        }, model_path)
        print(f"✓ Model saved to {model_path}")
        
        self.models['anomaly'] = model
        
        # Plot results
        self._plot_anomalies(feature_cols)
        
        return model, {'n_anomalies': n_anomalies, 'anomaly_rate': anomaly_rate}
    
    def _plot_forecast(self, model, forecast, train_df, test_df):
        """Plot forecasting results"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
        
        # Plot 1: Full forecast
        model.plot(forecast, ax=ax1)
        ax1.set_title('Sensor Temperature Forecast with Confidence Intervals', fontsize=14)
        ax1.set_xlabel('Time')
        ax1.set_ylabel('Sensor Value')
        
        # Plot 2: Components
        model.plot_components(forecast, ax=ax2)
        
        plt.tight_layout()
        plt.savefig('models/forecast_plot.png', dpi=100, bbox_inches='tight')
        print(f"✓ Forecast plot saved to models/forecast_plot.png")
        plt.close()
    
    def _plot_anomalies(self, feature_cols):
        """Plot anomaly detection results"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Anomaly Detection Analysis', fontsize=16)
        
        # Plot 1: Anomaly scores over time
        ax1 = axes[0, 0]
        for unit_id in self.df['unit_id'].unique()[:5]:  # First 5 units
            unit_data = self.df[self.df['unit_id'] == unit_id]
            ax1.plot(unit_data['time_cycle'], unit_data['anomaly_score'], 
                    alpha=0.6, label=f'Unit {unit_id}')
        ax1.set_xlabel('Time Cycle')
        ax1.set_ylabel('Anomaly Score')
        ax1.set_title('Anomaly Scores Over Time')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Anomaly score distribution
        ax2 = axes[0, 1]
        normal_scores = self.df[self.df['anomaly'] == 1]['anomaly_score']
        anomaly_scores = self.df[self.df['anomaly'] == -1]['anomaly_score']
        ax2.hist(normal_scores, bins=50, alpha=0.7, label='Normal', color='green')
        ax2.hist(anomaly_scores, bins=50, alpha=0.7, label='Anomaly', color='red')
        ax2.set_xlabel('Anomaly Score')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Score Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Anomalies vs RUL
        ax3 = axes[1, 0]
        ax3.scatter(self.df[self.df['anomaly'] == 1]['rul'], 
                   self.df[self.df['anomaly'] == 1]['anomaly_score'],
                   alpha=0.3, s=10, label='Normal', color='green')
        ax3.scatter(self.df[self.df['anomaly'] == -1]['rul'], 
                   self.df[self.df['anomaly'] == -1]['anomaly_score'],
                   alpha=0.7, s=20, label='Anomaly', color='red')
        ax3.set_xlabel('Remaining Useful Life (RUL)')
        ax3.set_ylabel('Anomaly Score')
        ax3.set_title('Anomalies vs Equipment Health')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Feature importance heatmap
        ax4 = axes[1, 1]
        anomaly_features = self.df[self.df['anomaly'] == -1][feature_cols].mean()
        normal_features = self.df[self.df['anomaly'] == 1][feature_cols].mean()
        diff = (anomaly_features - normal_features).values.reshape(1, -1)
        
        sns.heatmap(diff, annot=True, fmt='.3f', cmap='RdYlGn_r',
                   xticklabels=feature_cols, yticklabels=['Difference'],
                   ax=ax4, cbar_kws={'label': 'Anomaly - Normal'})
        ax4.set_title('Feature Deviation in Anomalies')
        
        plt.tight_layout()
        plt.savefig('models/anomaly_analysis.png', dpi=100, bbox_inches='tight')
        print(f"✓ Anomaly plot saved to models/anomaly_analysis.png")
        plt.close()


def main():
    """Main training pipeline"""
    print("=" * 60)
    print("Model Training Pipeline")
    print("=" * 60)
    
    trainer = ModelTrainer()
    
    # Train forecasting model
    forecast_model, forecast_metrics = trainer.train_forecasting_model(unit_id=1)
    
    # Train anomaly detector
    anomaly_model, anomaly_metrics = trainer.train_anomaly_detector(contamination=0.1)
    
    print("\n" + "=" * 60)
    print(" Training Complete!")
    print("=" * 60)
    print("\nModel Performance Summary:")
    print(f"  Forecasting RMSE: {forecast_metrics['rmse']:.4f}")
    print(f"  Forecasting MAE: {forecast_metrics['mae']:.4f}")
    print(f"  Anomalies Detected: {anomaly_metrics['n_anomalies']}")
    print(f"  Anomaly Rate: {anomaly_metrics['anomaly_rate']:.2f}%")
    
    print("\nNext step: Run the API server with 'uvicorn src.api:app --reload'")


if __name__ == "__main__":
    main()