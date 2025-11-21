# Quick Start Guide

## Option 1: Simple Setup (Recommended)

```bash
cd tracking-kalman
python3 setup_simple.py
python3 src/main.py --video data/test_video.avi
```

## Option 2: Manual Setup

```bash
cd tracking-kalman
pip install numpy opencv-python scipy matplotlib pandas pytest
python3 setup_simple.py  # Creates test video
python3 src/main.py --webcam 0
```

## Option 3: Virtual Environment (if needed)

```bash
cd tracking-kalman
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install numpy opencv-python scipy matplotlib pandas pytest
python3 setup_simple.py
python3 src/main.py --video data/test_video.avi
```

## Test Commands

```bash
# Run tests
python3 -m pytest src/tests -v

# Webcam tracking
python3 src/main.py --webcam 0

# Video tracking with recording
python3 src/main.py --video data/test_video.avi --record outputs/out.avi

# Color tracking (blue objects)
python3 src/main.py --webcam 0 --color-hsv "100,100,100,130,255,255"
```

## Troubleshooting

- **Python 3.14 issues**: Use `python3 setup_simple.py` instead of virtual environment
- **No webcam**: Use `--video data/test_video.avi` instead
- **Import errors**: Run `pip install numpy opencv-python` manually
- **Permission errors**: Run `chmod +x setup_simple.py`