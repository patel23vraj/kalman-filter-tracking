#!/usr/bin/env python3
"""
Main application for Kalman filter object tracking.

Provides CLI interface for real-time object tracking with various options.
"""

import argparse
import time
import cv2
import os
import sys
from typing import Optional

# Add src to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from kalman_filter import KalmanFilter2D
from detector_baseline import BaselineDetector
from detector_yolo_optional import YOLODetector
from tracker import ObjectTracker
from utils import set_seed, ensure_dirs, parse_hsv_range, validate_webcam, format_time
import visualize


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Kalman Filter Object Tracking System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Video source
    parser.add_argument('--video', type=str, default=None,
                       help='Video file path (if not specified, uses webcam)')
    parser.add_argument('--webcam', type=int, default=0,
                       help='Webcam index')
    
    # Detector options
    parser.add_argument('--use-yolo', action='store_true',
                       help='Use YOLO detector instead of baseline')
    parser.add_argument('--color-hsv', type=str, default=None,
                       help='HSV range for color detection: "H_low,S_low,V_low,H_high,S_high,V_high"')
    
    # Kalman filter parameters
    parser.add_argument('--dt', type=float, default=0.1,
                       help='Kalman filter time step')
    parser.add_argument('--proc-std', type=float, default=1.0,
                       help='Process noise standard deviation')
    parser.add_argument('--meas-std', type=float, default=5.0,
                       help='Measurement noise standard deviation')
    
    # Tracking parameters
    parser.add_argument('--trail-length', type=int, default=30,
                       help='Trail history length')
    parser.add_argument('--max-lost', type=int, default=10,
                       help='Max frames before tracker reset')
    
    # Output options
    parser.add_argument('--log-csv', type=str, default='outputs/tracking_log.csv',
                       help='CSV log file path')
    parser.add_argument('--display', type=bool, default=True,
                       help='Show video window')
    parser.add_argument('--record', type=str, default=None,
                       help='Save output video path')
    
    # Other options
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--debug', action='store_true',
                       help='Show debug information')
    
    return parser.parse_args()


def setup_video_source(args):
    """Setup video capture source."""
    if args.video:
        if not os.path.exists(args.video):
            print(f"Error: Video file not found: {args.video}")
            return None
        
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"Error: Could not open video file: {args.video}")
            return None
        
        print(f"Video source: {args.video}")
        
    else:
        if not validate_webcam(args.webcam):
            print(f"Error: Webcam {args.webcam} not available")
            return None
        
        cap = cv2.VideoCapture(args.webcam)
        if not cap.isOpened():
            print(f"Error: Could not open webcam {args.webcam}")
            return None
        
        print(f"Video source: Webcam {args.webcam}")
    
    return cap


def setup_detector(args):
    """Setup object detector."""
    if args.use_yolo:
        try:
            detector = YOLODetector()
            print("Detector: YOLO (YOLOv8)")
        except ImportError as e:
            print(f"YOLO detector not available: {e}")
            print("Falling back to baseline detector")
            detector = BaselineDetector()
    else:
        if args.color_hsv:
            try:
                hsv_range = parse_hsv_range(args.color_hsv)
                detector = BaselineDetector(mode='color', hsv_range=hsv_range)
                print(f"Detector: Baseline (HSV color) - Range: {hsv_range}")
            except ValueError as e:
                print(f"Invalid HSV range: {e}")
                print("Using default background subtraction")
                detector = BaselineDetector()
        else:
            detector = BaselineDetector()
            print("Detector: Baseline (MOG2)")
    
    return detector


def setup_output_video(args, cap):
    """Setup output video writer if recording."""
    if not args.record:
        return None
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create output directory
    os.makedirs(os.path.dirname(args.record), exist_ok=True)
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(args.record, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print(f"Error: Could not create output video: {args.record}")
        return None
    
    print(f"Recording to: {args.record}")
    return out


def main():
    """Main application loop."""
    args = parse_arguments()
    
    print("=== Kalman Filter Object Tracker ===")
    
    # Set random seed
    set_seed(args.seed)
    
    # Ensure output directories exist
    ensure_dirs(['outputs', 'data'])
    
    # Setup video source
    cap = setup_video_source(args)
    if cap is None:
        return 1
    
    # Setup detector
    detector = setup_detector(args)
    
    # Setup Kalman filter
    kalman = KalmanFilter2D(
        dt=args.dt,
        process_noise_std=args.proc_std,
        measurement_noise_std=args.meas_std
    )
    
    # Setup tracker
    tracker = ObjectTracker(kalman, detector, max_lost=args.max_lost)
    tracker.max_trail_length = args.trail_length
    
    # Setup output video
    out = setup_output_video(args, cap)
    
    print(f"Kalman params: dt={args.dt}, proc_std={args.proc_std}, meas_std={args.meas_std}")
    if args.display:
        print("Press 'q' to quit, 'r' to reset tracker, 'd' to toggle debug")
    
    # Main tracking loop
    frame_count = 0
    start_time = time.time()
    fps_update_interval = 30
    current_fps = 0
    show_debug = args.debug
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("End of video or failed to read frame")
                break
            
            # Update tracker
            measurement, prediction, detected = tracker.update(frame)
            
            # Draw visualizations
            if detected and measurement:
                visualize.draw_measurement(frame, measurement)
            
            if tracker.is_active and prediction:
                visualize.draw_prediction(frame, prediction)
                
                # Draw uncertainty ellipse
                ellipse_params = tracker.get_covariance_ellipse()
                if ellipse_params[2] > 0 and ellipse_params[3] > 0:
                    visualize.draw_covariance_ellipse(frame, *ellipse_params)
                
                # Draw velocity arrow
                velocity = tracker.get_velocity()
                visualize.draw_velocity_arrow(frame, prediction, velocity)
                
                # Draw trail
                trail = tracker.get_trail()
                if len(trail) > 1:
                    visualize.draw_trail(frame, trail)
            
            # Calculate and display FPS
            frame_count += 1
            if frame_count % fps_update_interval == 0:
                elapsed = time.time() - start_time
                current_fps = fps_update_interval / elapsed
                start_time = time.time()
            
            # Draw info
            info_lines = [
                f"Frame {frame_count}",
                f"FPS: {current_fps:.1f}",
                f"Detected: {'Yes' if detected else 'No'}",
                f"Active: {'Yes' if tracker.is_active else 'No'}",
                f"Lost: {tracker.lost_frames}/{args.max_lost}"
            ]
            
            if tracker.is_active and prediction:
                x, y, vx, vy = tracker.kalman.get_state()
                info_lines.extend([
                    f"Pos: ({x:.1f}, {y:.1f})",
                    f"Vel: ({vx:.1f}, {vy:.1f})"
                ])
            
            visualize.draw_info_text(frame, info_lines)
            
            # Show debug view
            if show_debug:
                debug_mask = detector.get_debug_mask(frame.copy())
                frame = visualize.create_debug_view(frame, debug_mask)
            
            # Display frame
            if args.display:
                cv2.imshow('Kalman Filter Tracker', frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    tracker.reset()
                    print("Tracker reset")
                elif key == ord('d'):
                    show_debug = not show_debug
                    print(f"Debug mode: {'ON' if show_debug else 'OFF'}")
            
            # Record frame
            if out:
                out.write(frame)
            
            # Print periodic updates
            if frame_count % 100 == 0:
                print(f"Frame {frame_count}: FPS = {current_fps:.1f}")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        # Cleanup
        cap.release()
        if out:
            out.release()
        if args.display:
            cv2.destroyAllWindows()
        
        # Save tracking log
        tracker.save_log(args.log_csv)
        
        # Print summary
        print("\n=== Tracking Complete ===")
        stats = tracker.get_stats()
        total_time = time.time() - (time.time() - frame_count / max(current_fps, 1))
        
        print(f"Total frames: {frame_count}")
        print(f"Average FPS: {current_fps:.1f}")
        if stats:
            print(f"Detections: {stats['detected_frames']}/{stats['total_frames']} ({stats['detection_rate']:.1%})")
        print(f"Log saved: {args.log_csv}")
        if args.record:
            print(f"Video saved: {args.record}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())