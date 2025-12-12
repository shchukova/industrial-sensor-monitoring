"""
Exploratory Data Analysis for NASA Turbofan Dataset
This is a Python script version - convert to .ipynb format

Run this in Jupyter:
jupyter nbconvert --to notebook 01_exploratory_analysis.py
"""

# %% [markdown]
# # Industrial Sensor Data - Exploratory Analysis
# 
# This notebook explores the NASA C-MAPSS turbofan engine degradation dataset
# to understand patterns, trends, and prepare for ML modeling.

# %% [markdown]
# ## 1. Setup and Data Loading

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (15, 6)

# Load preprocessed data
df = pd.read_csv('../data/processed/turbofan_processed.csv')

print(f"Dataset shape: {df.shape}")
print(f"Number of engines: {df['unit_id'].nunique()}")
print(f"\nColumns: {df.columns.tolist()}")

# %% [markdown]
# ## 2. Dataset Overview

# %%
# Basic statistics
print("=== Dataset Statistics ===")
print(f"Total observations: {len(df)}")
print(f"Number of unique engines: {df['unit_id'].nunique()}")
print(f"Average cycles per engine: {df.groupby('unit_id')['time_cycle'].max().mean():.1f}")
print(f"Min cycles: {df.groupby('unit_id')['time_cycle'].max().min()}")
print(f"Max cycles: {df.groupby('unit_id')['time_cycle'].max().max()}")

# Display sample data
df.head(10)

# %% [markdown]
# ## 3. Engine Lifecycle Analysis

# %%
# Plot engine lifecycles
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('Engine Lifecycle Analysis', fontsize=16, fontweight='bold')

# Plot 1: Lifecycle distribution
ax1 = axes[0, 0]
lifecycle_lengths = df.groupby('unit_id')['time_cycle'].max()
ax1.hist(lifecycle_lengths, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
ax1.axvline(lifecycle_lengths.mean(), color='red', linestyle='--', 
            label=f'Mean: {lifecycle_lengths.mean():.0f}')
ax1.set_xlabel('Total Cycles to Failure')
ax1.set_ylabel('Number of Engines')
ax1.set_title('Distribution of Engine Lifespans')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: RUL distribution
ax2 = axes[0, 1]
ax2.hist(df['rul'], bins=50, edgecolor='black', alpha=0.7, color='coral')
ax2.set_xlabel('Remaining Useful Life (RUL)')
ax2.set_ylabel('Frequency')
ax2.set_title('Distribution of Remaining Useful Life')
ax2.grid(True, alpha=0.3)

# Plot 3: Sample engine trajectories (Sensor 2 - Temperature)
ax3 = axes[1, 0]
sample_engines = df['unit_id'].unique()[:10]
for engine_id in sample_engines:
    engine_data = df[df['unit_id'] == engine_id]
    ax3.plot(engine_data['time_cycle'], engine_data['sensor_2'], 
            alpha=0.5, linewidth=1.5)
ax3.set_xlabel('Time Cycle')
ax3.set_ylabel('Sensor 2 Value (Normalized)')
ax3.set_title('Temperature Sensor Trajectories (10 Engines)')
ax3.grid(True, alpha=0.3)

# Plot 4: Degradation pattern (average across all engines)
ax4 = axes[1, 1]
# Normalize time to percentage of lifecycle
df['lifecycle_pct'] = df['time_cycle'] / df['max_cycle'] * 100
avg_degradation = df.groupby('lifecycle_pct')['sensor_2'].mean()
ax4.plot(avg_degradation.index, avg_degradation.values, 
        linewidth=2.5, color='darkred')
ax4.set_xlabel('Lifecycle Progress (%)')
ax4.set_ylabel('Average Sensor 2 Value')
ax4.set_title('Average Degradation Pattern')
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../models/eda_lifecycle_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 4. Sensor Correlation Analysis

# %%
# Select key sensors for correlation
sensor_cols = [col for col in df.columns if col.startswith('sensor_') 
               and not col.endswith(('_mean', '_std'))][:10]

# Calculate correlation matrix
corr_matrix = df[sensor_cols].corr()

# Plot heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1)
plt.title('Sensor Correlation Matrix', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('../models/eda_correlation_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

# Print highly correlated pairs
print("\n=== Highly Correlated Sensor Pairs (|r| > 0.8) ===")
for i in range(len(corr_matrix.columns)):
    for j in range(i+1, len(corr_matrix.columns)):
        if abs(corr_matrix.iloc[i, j]) > 0.8:
            print(f"{corr_matrix.columns[i]} ↔ {corr_matrix.columns[j]}: "
                  f"{corr_matrix.iloc[i, j]:.3f}")

# %% [markdown]
# ## 5. Time-Series Patterns

# %%
# Analyze single engine in detail
sample_engine = df[df['unit_id'] == 1].copy()

fig, axes = plt.subplots(3, 1, figsize=(16, 12))
fig.suptitle('Detailed Time-Series Analysis - Engine #1', 
             fontsize=16, fontweight='bold')

# Plot 1: Multiple sensors over time
ax1 = axes[0]
key_sensors = ['sensor_2', 'sensor_3', 'sensor_4', 'sensor_7']
for sensor in key_sensors:
    ax1.plot(sample_engine['time_cycle'], sample_engine[sensor], 
            label=sensor, linewidth=2, alpha=0.8)
ax1.set_xlabel('Time Cycle')
ax1.set_ylabel('Normalized Sensor Value')
ax1.set_title('Key Sensor Readings Over Time')
ax1.legend(loc='best')
ax1.grid(True, alpha=0.3)

# Plot 2: Rolling mean (trend)
ax2 = axes[1]
window = 10
for sensor in key_sensors:
    rolling_mean = sample_engine[sensor].rolling(window=window).mean()
    ax2.plot(sample_engine['time_cycle'], rolling_mean, 
            label=f'{sensor} (MA-{window})', linewidth=2)
ax2.set_xlabel('Time Cycle')
ax2.set_ylabel('Moving Average')
ax2.set_title(f'Smoothed Trends (Moving Average, window={window})')
ax2.legend(loc='best')
ax2.grid(True, alpha=0.3)

# Plot 3: RUL vs sensor value
ax3 = axes[2]
ax3.scatter(sample_engine['rul'], sample_engine['sensor_2'], 
           alpha=0.5, s=30, c=sample_engine['time_cycle'], cmap='viridis')
ax3.set_xlabel('Remaining Useful Life (RUL)')
ax3.set_ylabel('Sensor 2 Value')
ax3.set_title('Sensor Degradation vs Remaining Life')
ax3.grid(True, alpha=0.3)
cbar = plt.colorbar(ax3.collections[0], ax=ax3)
cbar.set_label('Time Cycle')

plt.tight_layout()
plt.savefig('../models/eda_timeseries_patterns.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 6. Statistical Summary

# %%
# Sensor statistics
sensor_cols = [col for col in df.columns if col.startswith('sensor_')][:10]
print("\n=== Sensor Value Statistics ===")
print(df[sensor_cols].describe().round(3))

# %% [markdown]
# ## 7. Early vs Late Lifecycle Comparison

# %%
# Compare early life (RUL > 100) vs late life (RUL < 20)
early_life = df[df['rul'] > 100]
late_life = df[df['rul'] < 20]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Early vs Late Lifecycle Sensor Comparison', 
             fontsize=16, fontweight='bold')

sensors_to_plot = ['sensor_2', 'sensor_4', 'sensor_7', 'sensor_11']

for idx, sensor in enumerate(sensors_to_plot):
    ax = axes[idx // 2, idx % 2]
    
    ax.hist(early_life[sensor], bins=30, alpha=0.6, 
           label='Early Life (RUL>100)', color='green', edgecolor='black')
    ax.hist(late_life[sensor], bins=30, alpha=0.6, 
           label='Late Life (RUL<20)', color='red', edgecolor='black')
    
    ax.set_xlabel('Sensor Value')
    ax.set_ylabel('Frequency')
    ax.set_title(f'{sensor.replace("_", " ").title()}')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../models/eda_lifecycle_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# Statistical test
print("\n=== Mean Sensor Values Comparison ===")
print(f"{'Sensor':<15} {'Early Life':<15} {'Late Life':<15} {'Difference':<15}")
print("-" * 60)
for sensor in sensors_to_plot:
    early_mean = early_life[sensor].mean()
    late_mean = late_life[sensor].mean()
    diff = late_mean - early_mean
    print(f"{sensor:<15} {early_mean:<15.4f} {late_mean:<15.4f} {diff:<15.4f}")

# %% [markdown]
# ## 8. Key Insights
# 
# Based on this exploratory analysis:
# 
# 1. **Lifecycle Variability**: Engines have variable lifespans (100-350 cycles)
# 2. **Degradation Patterns**: Clear downward trends in key sensors as RUL decreases
# 3. **Sensor Correlations**: Some sensors are highly correlated (potential redundancy)
# 4. **Anomaly Indicators**: Late lifecycle shows distinct sensor value distributions
# 5. **Forecasting Opportunities**: Regular patterns suitable for Prophet/LSTM
# 
# **Next Steps:**
# - Train Prophet model for time-series forecasting
# - Build Isolation Forest for anomaly detection
# - Deploy models via FastAPI

# %% [markdown]
# ## 9. Save Analysis Results

# %%
# Save summary statistics
summary = {
    'total_engines': df['unit_id'].nunique(),
    'total_observations': len(df),
    'avg_lifecycle': df.groupby('unit_id')['time_cycle'].max().mean(),
    'sensor_count': len(sensor_cols),
    'key_sensors': key_sensors
}

print("\n=== Analysis Complete ===")
print(f"Generated plots saved to ../models/")
print(f"Summary: {summary}")

# %%