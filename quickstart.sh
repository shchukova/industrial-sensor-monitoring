#!/bin/bash

# Industrial Sensor Monitoring - Quick Start Script
# This script sets up and runs the entire pipeline

set -e  # Exit on error

echo "=========================================="
echo "Industrial Sensor Monitoring Quick Start"
echo "=========================================="
echo ""

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check Python version
echo -e "${BLUE}Checking Python version...${NC}"
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Found Python $python_version"
echo ""

# Create virtual environment
echo -e "${BLUE}Setting up virtual environment...${NC}"
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
source venv/bin/activate
echo "✓ Virtual environment activated"
echo ""

# Install dependencies
echo -e "${BLUE}Installing dependencies...${NC}"
pip install --upgrade pip > /dev/null 2>&1
pip install -r requirements.txt > /dev/null 2>&1
echo "✓ Dependencies installed"
echo ""

# Check for data
echo -e "${BLUE}Checking for dataset...${NC}"
if [ ! -f "data/raw/train_FD001.txt" ]; then
    echo -e "${RED}NASA dataset not found!${NC}"
    echo "Generating sample data for testing..."
    python scripts/generate_sample_data.py
else
    echo "✓ Dataset found"
fi
echo ""

# Run preprocessing
echo -e "${BLUE}Running data preprocessing...${NC}"
python src/preprocessing.py
echo "✓ Preprocessing complete"
echo ""

# Train models
echo -e "${BLUE}Training models...${NC}"
echo "This may take 2-3 minutes..."
python src/train_models.py
echo "✓ Models trained"
echo ""

# Run tests
echo -e "${BLUE}Running tests...${NC}"
pytest tests/ -v --tb=short
echo "✓ Tests passed"
echo ""

# Start API server
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Setup Complete!${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "Starting API server..."
echo ""
echo "Available endpoints:"
echo "  - API Docs:    http://localhost:8000/docs"
echo "  - Health:      http://localhost:8000/health"
echo "  - Forecast:    http://localhost:8000/forecast"
echo "  - Anomaly:     http://localhost:8000/detect-anomaly"
echo "  - Metrics:     http://localhost:8000/metrics"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

# Start server
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload