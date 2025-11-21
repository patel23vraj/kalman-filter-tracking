#!/usr/bin/env python3
"""Simple setup script that works without dependencies."""

import os
import sys
import subprocess

def run_command(cmd):
    """Run command and return success status."""
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error: {e}")
        print(f"Output: {e.stdout}")
        print(f"Error: {e.stderr}")
        return False

def main():
    print("=== Simple Kalman Filter Setup ===")
    
    # Create directories
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    print("Directories created")
    
    # Install dependencies directly
    print("Installing dependencies...")
    deps = [
        "numpy",
        "opencv-python", 
        "scipy",
        "matplotlib",
        "pandas",
        "pytest"
    ]
    
    for dep in deps:
        print(f"Installing {dep}...")
        if not run_command(f"pip install {dep}"):
            print(f"Failed to install {dep}, continuing...")
    
    # Create simple test video
    print("Creating test video...")
    try:
        import cv2
        import numpy as np
        
        # Create simple test video
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter('data/test_video.avi', fourcc, 30, (640, 480))
        
        for i in range(300):  # 10 seconds at 30 FPS
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            # Moving circle
            x = int(100 + (i * 400) / 300)
            y = int(240 + 50 * np.sin(i * 0.1))
            cv2.circle(frame, (x, y), 20, (0, 255, 0), -1)
            out.write(frame)
        
        out.release()
        print("Test video created: data/test_video.avi")
        
    except Exception as e:
        print(f"Could not create test video: {e}")
    
    print("\n=== Setup Complete ===")
    print("Run: python src/main.py --video data/test_video.avi")
    print("Or: python src/main.py --webcam 0")

if __name__ == "__main__":
    main()