"""
Generate sample turbofan data for testing
Use this if you don't have the NASA dataset yet
"""

import pandas as pd
import numpy as np
from pathlib import Path

def generate_engine_data(engine_id, max_cycles, num_sensors=21):
    """
    Generate synthetic sensor data for one engine
    Simulates degradation over time
    """
    cycles = range(1, max_cycles + 1)
    data = []
    
    for cycle in cycles:
        # Calculate degradation factor (increases over time)
        degradation = 1 + (cycle / max_cycles) * 0.5
        
        # Base values for settings (operational conditions)
        setting_1 = np.random.uniform(-0.0007, 0.0005)
        setting_2 = np.random.uniform(0.0002, 0.0005)
        setting_3 = np.random.uniform(100, 100)
        
        # Generate sensor readings with degradation
        sensor_values = []
        
        for sensor_idx in range(1, num_sensors + 1):
            # Base value
            base_value = np.random.uniform(0.4, 0.6)
            
            # Add degradation trend
            trend = (cycle / max_cycles) * np.random.uniform(-0.3, 0.3)
            
            # Add noise
            noise = np.random.normal(0, 0.05)
            
            # Some sensors increase with degradation, others decrease
            if sensor_idx in [2, 3, 4, 11, 12]:  # Temperature sensors
                value = base_value + trend * degradation + noise
            elif sensor_idx in [7, 8, 9]:  # Pressure sensors
                value = base_value - trend * degradation + noise
            else:
                value = base_value + noise
            
            # Clip to reasonable range
            value = np.clip(value, 0, 1)
            sensor_values.append(value)
        
        # Create row
        row = [engine_id, cycle, setting_1, setting_2, setting_3] + sensor_values
        data.append(row)
    
    return data


def main():
    """Generate sample dataset"""
    print("Generating sample turbofan data...")
    
    # Parameters
    num_engines = 20  # Smaller dataset for quick testing
    min_cycles = 150
    max_cycles = 300
    
    # Column names
    columns = ['unit_id', 'time_cycle', 'setting_1', 'setting_2', 'setting_3']
    columns += [f'sensor_{i}' for i in range(1, 22)]
    
    # Generate data for all engines
    all_data = []
    
    for engine_id in range(1, num_engines + 1):
        # Random lifecycle length
        cycles = np.random.randint(min_cycles, max_cycles)
        
        # Generate engine data
        engine_data = generate_engine_data(engine_id, cycles)
        all_data.extend(engine_data)
        
        print(f"✓ Generated Engine {engine_id}: {cycles} cycles")
    
    # Create DataFrame
    df = pd.DataFrame(all_data, columns=columns)
    
    # Save to file
    output_dir = Path('data/raw')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'train_FD001.txt'
    
    # Save as space-separated (matching NASA format)
    df.to_csv(output_path, sep=' ', index=False, header=False)
    
    print(f"\nSample data generated successfully!")
    print(f"Saved to: {output_path}")
    print(f"\nDataset statistics:")
    print(f"  Total engines: {num_engines}")
    print(f"  Total observations: {len(df)}")
    print(f"  Avg cycles per engine: {len(df) / num_engines:.1f}")
    print(f"\nNext step: Run python src/preprocessing.py")


if __name__ == "__main__":
    main()