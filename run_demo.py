#!/usr/bin/env python3
"""Demo script that works with system Python and checks dependencies."""

import sys
import os

def check_dependencies():
    """Check if required packages are available."""
    missing = []
    
    try:
        import numpy
        print("✓ numpy available")
    except ImportError:
        missing.append("numpy")
    
    try:
        import cv2
        print("✓ opencv available")
    except ImportError:
        missing.append("opencv-python")
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("\nInstall options:")
        print("1. Virtual environment:")
        print("   python3 -m venv .venv")
        print("   source .venv/bin/activate")
        print("   pip install numpy opencv-python")
        print("\n2. System packages (if available):")
        print("   pip3 install --break-system-packages numpy opencv-python")
        print("\n3. Homebrew (macOS):")
        print("   brew install opencv")
        return False
    
    return True

def run_demo():
    """Run the tracking demo."""
    if not check_dependencies():
        return 1
    
    # Add src to path
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
    
    try:
        from main_minimal import main
        return main()
    except Exception as e:
        print(f"Error running demo: {e}")
        return 1

if __name__ == "__main__":
    print("=== Kalman Filter Tracking Demo ===")
    sys.exit(run_demo())