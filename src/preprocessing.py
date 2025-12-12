"""
Data preprocessing for NASA Turbofan Engine Dataset
Handles loading, cleaning, and feature engineering for time-series analysis
"""

import pandas as pd
import numpy as np
from pathlib import Path


class TurbofanDataProcessor:
    """Process NASA CMAPSS turbofan engine degradation data"""
    
    # Column names for the dataset
    COLUMN_NAMES = ['unit_id', 'time_cycle', 'setting_1', 'setting_2', 'setting_3'] + \
                   [f'sensor_{i}' for i in range(1, 22)]
    
    def __init__(self, data_path='data/raw/train_FD001.txt'):
        self.data_path = data_path
        self.df = None
        
    def load_data(self):
        """Load raw turbofan data"""
        print(f"Loading data from {self.data_path}...")
        
        self.df = pd.read_csv(
            self.data_path,
            sep='\s+',  # whitespace separated
            header=None,
            names=self.COLUMN_NAMES
        )
        
        print(f"✓ Loaded {len(self.df)} records for {self.df['unit_id'].nunique()} engines")
        return self.df
    
    def calculate_rul(self):
        """Calculate Remaining Useful Life (RUL) for each engine"""
        # RUL = max cycles - current cycle for each engine
        max_cycles = self.df.groupby('unit_id')['time_cycle'].max().reset_index()
        max_cycles.columns = ['unit_id', 'max_cycle']
        
        self.df = self.df.merge(max_cycles, on='unit_id')
        self.df['rul'] = self.df['max_cycle'] - self.df['time_cycle']
        
        print("✓ Calculated Remaining Useful Life (RUL)")
        return self.df
    
    def create_time_features(self):
        """Create rolling window features for time-series analysis"""
        # Select key sensors (temperature, pressure)
        key_sensors = ['sensor_2', 'sensor_3', 'sensor_4', 'sensor_7', 
                       'sensor_11', 'sensor_12', 'sensor_15', 'sensor_20']
        
        for sensor in key_sensors:
            # Rolling mean (7-cycle window)
            self.df[f'{sensor}_rolling_mean'] = (
                self.df.groupby('unit_id')[sensor]
                .transform(lambda x: x.rolling(window=7, min_periods=1).mean())
            )
            
            # Rolling std (7-cycle window)
            self.df[f'{sensor}_rolling_std'] = (
                self.df.groupby('unit_id')[sensor]
                .transform(lambda x: x.rolling(window=7, min_periods=1).std())
            )
        
        # Fill NaN in rolling std with 0 (first few rows)
        self.df.fillna(0, inplace=True)
        
        print("✓ Created rolling window features")
        return self.df
    
    def normalize_features(self):
        """Normalize sensor readings to 0-1 range per engine"""
        from sklearn.preprocessing import MinMaxScaler
        
        # Sensors to normalize
        sensor_cols = [col for col in self.df.columns if col.startswith('sensor_')]
        
        scaler = MinMaxScaler()
        
        for unit_id in self.df['unit_id'].unique():
            mask = self.df['unit_id'] == unit_id
            self.df.loc[mask, sensor_cols] = scaler.fit_transform(
                self.df.loc[mask, sensor_cols]
            )
        
        print("Normalized sensor features")
        return self.df
    
    def prepare_for_forecasting(self, unit_id=1):
        """
        Prepare data for Prophet forecasting model
        Returns dataframe with 'ds' (timestamp) and 'y' (value) columns
        """
        unit_data = self.df[self.df['unit_id'] == unit_id].copy()
        
        # Use sensor_2 (temperature) as target
        prophet_df = pd.DataFrame({
            'ds': pd.date_range(start='2020-01-01', periods=len(unit_data), freq='H'),
            'y': unit_data['sensor_2'].values
        })
        
        return prophet_df
    
    def prepare_for_anomaly_detection(self):
        """
        Prepare feature matrix for anomaly detection
        Returns features for all engines
        """
        # Select features for anomaly detection
        feature_cols = ['sensor_2', 'sensor_3', 'sensor_4', 'sensor_7',
                       'sensor_11', 'sensor_15', 'sensor_20', 'rul']
        
        X = self.df[feature_cols].values
        
        return X, feature_cols
    
    def save_processed_data(self, output_path='data/processed/turbofan_processed.csv'):
        """Save processed dataframe"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(output_path, index=False)
        print(f" Saved processed data to {output_path}")
    
    def get_statistics(self):
        """Print dataset statistics"""
        print("\n=== Dataset Statistics ===")
        print(f"Number of engines: {self.df['unit_id'].nunique()}")
        print(f"Total cycles: {len(self.df)}")
        print(f"Avg cycles per engine: {self.df.groupby('unit_id')['time_cycle'].max().mean():.1f}")
        print(f"Max RUL: {self.df['rul'].max()}")
        print(f"Number of features: {len(self.df.columns)}")
        print("\nSensor value ranges:")
        sensor_cols = [col for col in self.df.columns if col.startswith('sensor_') 
                      and not col.endswith(('_mean', '_std'))]
        print(self.df[sensor_cols[:5]].describe())


def main():
    """Main preprocessing pipeline"""
    print("=" * 60)
    print("NASA Turbofan Data Preprocessing Pipeline")
    print("=" * 60)
    
    processor = TurbofanDataProcessor()
    
    # Load and process
    processor.load_data()
    processor.calculate_rul()
    processor.create_time_features()
    processor.normalize_features()
    
    # Save
    processor.save_processed_data()
    
    # Statistics
    processor.get_statistics()
    
    print("\n Preprocessing complete!")
    print("Next step: Run train_models.py to train forecasting and anomaly detection models")


if __name__ == "__main__":
    main()