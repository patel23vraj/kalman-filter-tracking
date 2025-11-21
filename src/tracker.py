"""
Object tracker combining Kalman filter with detector.

Handles tracking state, occlusion recovery, and CSV logging.
"""

import time
import pandas as pd
from typing import Optional, Tuple, List
import numpy as np

from .kalman_filter import KalmanFilter2D


class ObjectTracker:
    """Object tracker with Kalman filter and occlusion handling."""
    
    def __init__(self, kalman_filter: KalmanFilter2D, detector, max_lost: int = 10):
        """
        Initialize tracker.
        
        Args:
            kalman_filter: KalmanFilter2D instance
            detector: Detector instance (BaselineDetector or YOLODetector)
            max_lost: Maximum frames without detection before reset
        """
        self.kalman = kalman_filter
        self.detector = detector
        self.max_lost = max_lost
        
        # Tracking state
        self.is_active = False
        self.lost_frames = 0
        self.frame_count = 0
        
        # Logging data
        self.log_data = []
        self.start_time = time.time()
        
        # Trail for visualization
        self.position_trail = []
        self.max_trail_length = 50
    
    def update(self, frame: np.ndarray) -> Tuple[Optional[Tuple[float, float]], 
                                                Optional[Tuple[float, float]], bool]:
        """
        Update tracker with new frame.
        
        Args:
            frame: Input BGR image
            
        Returns:
            Tuple of (measurement, prediction, detected)
            - measurement: (x, y) if detected, None otherwise
            - prediction: (x, y) Kalman prediction
            - detected: Boolean indicating if object was detected
        """
        current_time = time.time() - self.start_time
        
        # Get measurement from detector
        measurement = self.detector.detect(frame)
        detected = measurement is not None
        
        # Always predict first
        self.kalman.predict()
        
        if detected:
            # Update Kalman filter with measurement
            self.kalman.update(measurement)
            self.lost_frames = 0
            self.is_active = True
            
        else:
            # No detection - increment lost counter
            self.lost_frames += 1
            
            # Reset if lost too long
            if self.lost_frames > self.max_lost:
                self.is_active = False
                self.lost_frames = 0
                # Reset Kalman filter for next detection
                self.kalman.initialized = False
                self.kalman.P = np.eye(4, dtype=np.float32) * 100
        
        # Get current state estimate
        x, y, vx, vy = self.kalman.get_state()
        prediction = (x, y)
        
        # Update position trail
        if self.is_active:
            self.position_trail.append(prediction)
            if len(self.position_trail) > self.max_trail_length:
                self.position_trail.pop(0)
        
        # Log data
        self._log_frame(current_time, measurement, prediction, detected)
        
        self.frame_count += 1
        
        return measurement, prediction, detected
    
    def _log_frame(self, timestamp: float, measurement: Optional[Tuple[float, float]], 
                   prediction: Tuple[float, float], detected: bool) -> None:
        """Log frame data for CSV export."""
        measured_x = measurement[0] if measurement else None
        measured_y = measurement[1] if measurement else None
        
        self.log_data.append({
            'frame': self.frame_count,
            'timestamp': f"{timestamp:.4f}",
            'measured_x': f"{measured_x:.1f}" if measured_x is not None else "",
            'measured_y': f"{measured_y:.1f}" if measured_y is not None else "",
            'predicted_x': f"{prediction[0]:.1f}",
            'predicted_y': f"{prediction[1]:.1f}",
            'detected': detected
        })
    
    def get_velocity(self) -> Tuple[float, float]:
        """Get current velocity estimate."""
        _, _, vx, vy = self.kalman.get_state()
        return (vx, vy)
    
    def get_covariance_ellipse(self) -> Tuple[float, float, float, float, float]:
        """Get uncertainty ellipse parameters."""
        return self.kalman.get_covariance_ellipse()
    
    def get_trail(self) -> List[Tuple[float, float]]:
        """Get position trail for visualization."""
        return self.position_trail.copy()
    
    def save_log(self, filepath: str) -> None:
        """
        Save tracking log to CSV file.
        
        Args:
            filepath: Output CSV file path
        """
        if not self.log_data:
            print("No tracking data to save")
            return
        
        df = pd.DataFrame(self.log_data)
        df.to_csv(filepath, index=False)
        print(f"Tracking log saved: {filepath}")
    
    def get_stats(self) -> dict:
        """Get tracking statistics."""
        if not self.log_data:
            return {}
        
        total_frames = len(self.log_data)
        detected_frames = sum(1 for entry in self.log_data if entry['detected'])
        detection_rate = detected_frames / total_frames if total_frames > 0 else 0
        
        return {
            'total_frames': total_frames,
            'detected_frames': detected_frames,
            'detection_rate': detection_rate,
            'max_lost_frames': self.max_lost,
            'current_lost_frames': self.lost_frames,
            'is_active': self.is_active
        }
    
    def reset(self) -> None:
        """Reset tracker state."""
        self.is_active = False
        self.lost_frames = 0
        self.kalman.initialized = False
        self.kalman.P = np.eye(4, dtype=np.float32) * 100
        self.position_trail.clear()
        print("Tracker reset")