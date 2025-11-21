#!/usr/bin/env python3
"""Minimal main application that works with built-in libraries only."""

import argparse
import time
import sys
import os

# Check for required modules
try:
    import cv2
    import numpy as np
except ImportError as e:
    print(f"Missing required module: {e}")
    print("Install with: pip3 install opencv-python numpy")
    sys.exit(1)

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from kalman_filter import KalmanFilter2D
from detector_baseline import BaselineDetector
from tracker_minimal import ObjectTracker
import visualize


def main():
    parser = argparse.ArgumentParser(description="Minimal Kalman Filter Tracker")
    parser.add_argument('--video', type=str, help='Video file path')
    parser.add_argument('--webcam', type=int, default=0, help='Webcam index')
    parser.add_argument('--dt', type=float, default=0.1, help='Time step')
    parser.add_argument('--display', action='store_true', default=True, help='Show display')
    args = parser.parse_args()
    
    print("=== Minimal Kalman Filter Tracker ===")
    
    # Setup video source
    if args.video and os.path.exists(args.video):
        cap = cv2.VideoCapture(args.video)
        print(f"Video: {args.video}")
    else:
        cap = cv2.VideoCapture(args.webcam)
        print(f"Webcam: {args.webcam}")
    
    if not cap.isOpened():
        print("Error: Could not open video source")
        return 1
    
    # Setup components
    detector = BaselineDetector()
    kalman = KalmanFilter2D(dt=args.dt)
    tracker = ObjectTracker(kalman, detector)
    
    print("Press 'q' to quit")
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Update tracker
            measurement, prediction, detected = tracker.update(frame)
            
            # Draw visualizations
            if detected and measurement:
                try:
                    x, y = int(float(measurement[0])), int(float(measurement[1]))
                    cv2.circle(frame, (x, y), 8, (0, 0, 255), -1)
                except (ValueError, TypeError):
                    pass
            
            if tracker.is_active and prediction:
                try:
                    x, y = prediction[0], prediction[1]
                    if abs(x) < 5000 and abs(y) < 5000:  # Sanity check
                        x, y = int(x), int(y)
                        cv2.line(frame, (x-6, y), (x+6, y), (255, 0, 0), 3)
                        cv2.line(frame, (x, y-6), (x, y+6), (255, 0, 0), 3)
                except:
                    pass
            
            # Show frame
            if args.display:
                cv2.imshow('Tracker', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            frame_count += 1
            if frame_count % 30 == 0:
                fps = 30 / (time.time() - start_time)
                print(f"Frame {frame_count}, FPS: {fps:.1f}")
                start_time = time.time()
    
    except KeyboardInterrupt:
        print("\nStopped by user")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        # Save log
        os.makedirs('outputs', exist_ok=True)
        tracker.save_log('outputs/tracking_log.csv')
        
        stats = tracker.get_stats()
        print(f"Total frames: {frame_count}")
        if stats:
            print(f"Detection rate: {stats['detection_rate']:.1%}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())