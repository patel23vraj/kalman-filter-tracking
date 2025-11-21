#!/bin/bash
# Setup and run complete tracking pipeline

echo "=== Kalman Filter Object Tracking - Setup & Run ==="

# Check if we're on macOS/Linux or Windows
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
    echo "Windows detected - use PowerShell script instead:"
    echo "python -m venv .venv"
    echo ".\.venv\Scripts\Activate.ps1"
    echo "pip install --upgrade pip"
    echo "pip install -r requirements.txt"
    exit 1
fi

# Create virtual environment (macOS/Linux)
echo "Creating virtual environment..."
python3 -m venv .venv

# Activate virtual environment
echo "Activating virtual environment..."
source .venv/bin/activate

# Upgrade pip and install dependencies
echo "Installing dependencies..."
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

# Create directories
echo "Creating directories..."
mkdir -p data outputs

# Download sample video (create test video if download fails)
echo "Setting up test video..."
python3 -c "
import sys
import os
sys.path.append('src')
from utils import download_sample_video, create_test_video

# Try to download sample video
success = download_sample_video('data/sample_video.mp4')

if not success:
    print('Download failed, creating test video...')
    create_test_video('data/sample_video.mp4', duration=10, fps=30)
    print('Test video created: data/sample_video.mp4')
"

# Check if video file exists
if [ ! -f "data/sample_video.mp4" ]; then
    echo "Error: No video file available for testing"
    echo "Please place a video file at data/sample_video.mp4"
    exit 1
fi

# Run tests first
echo "Running unit tests..."
python3 -m pytest src/tests -v

if [ $? -ne 0 ]; then
    echo "Tests failed! Please check the implementation."
    exit 1
fi

echo "All tests passed!"

# Run tracking on sample video
echo "Running tracking on sample video..."
python3 src/main.py --video data/sample_video.mp4 --display False --record outputs/out.avi --log-csv outputs/tracking_log.csv

# Check if tracking completed successfully
if [ $? -eq 0 ]; then
    echo "Tracking completed successfully!"
else
    echo "Tracking failed!"
    exit 1
fi

# Print results
echo ""
echo "=== Results ==="
echo "Tracking log: outputs/tracking_log.csv"
echo "Output video: outputs/out.avi"

# Show file sizes if files exist
if [ -f "outputs/tracking_log.csv" ]; then
    echo "Log file size: $(wc -l < outputs/tracking_log.csv) lines"
fi

if [ -f "outputs/out.avi" ]; then
    echo "Video file size: $(du -h outputs/out.avi | cut -f1)"
fi

# List all output files
echo ""
echo "Output files:"
ls -lh outputs/

echo ""
echo "=== Quick Start Commands ==="
echo "1. source .venv/bin/activate"
echo "2. python3 src/main.py --webcam 0"
echo "3. python3 src/main.py --video data/sample_video.mp4"

echo ""
echo "=== Setup Complete ==="
echo "Virtual environment: .venv"
echo "To activate: source .venv/bin/activate"
echo "To run webcam tracking: python3 src/main.py --webcam 0"
echo "To run video tracking: python3 src/main.py --video data/sample_video.mp4"