"""Minimal tracker without pandas dependency."""

import time
import csv
from typing import Optional, Tuple, List
import numpy as np

from kalman_filter import KalmanFilter2D


class ObjectTracker:
    """Object tracker with Kalman filter and occlusion handling."""
    
    def __init__(self, kalman_filter: KalmanFilter2D, detector, max_lost: int = 10):
        self.kalman = kalman_filter
        self.detector = detector
        self.max_lost = max_lost
        
        self.is_active = False
        self.lost_frames = 0
        self.frame_count = 0
        
        self.log_data = []
        self.start_time = time.time()
        self.position_trail = []
        self.max_trail_length = 50
    
    def update(self, frame: np.ndarray) -> Tuple[Optional[Tuple[float, float]], 
                                                Optional[Tuple[float, float]], bool]:
        current_time = time.time() - self.start_time
        measurement = self.detector.detect(frame)
        detected = measurement is not None
        
        self.kalman.predict()
        
        if detected:
            self.kalman.update(measurement)
            self.lost_frames = 0
            self.is_active = True
        else:
            self.lost_frames += 1
            if self.lost_frames > self.max_lost:
                self.is_active = False
                self.lost_frames = 0
                self.kalman.initialized = False
                self.kalman.P = np.eye(4, dtype=np.float32) * 10
        
        x, y, vx, vy = self.kalman.get_state()
        prediction = (x, y)
        
        if self.is_active:
            self.position_trail.append(prediction)
            if len(self.position_trail) > self.max_trail_length:
                self.position_trail.pop(0)
        
        self._log_frame(current_time, measurement, prediction, detected)
        self.frame_count += 1
        
        return measurement, prediction, detected
    
    def _log_frame(self, timestamp: float, measurement: Optional[Tuple[float, float]], 
                   prediction: Tuple[float, float], detected: bool) -> None:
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
        _, _, vx, vy = self.kalman.get_state()
        return (vx, vy)
    
    def get_covariance_ellipse(self) -> Tuple[float, float, float, float, float]:
        return self.kalman.get_covariance_ellipse()
    
    def get_trail(self) -> List[Tuple[float, float]]:
        return self.position_trail.copy()
    
    def save_log(self, filepath: str) -> None:
        if not self.log_data:
            print("No tracking data to save")
            return
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['frame', 'timestamp', 'measured_x', 'measured_y', 'predicted_x', 'predicted_y', 'detected'])
            writer.writeheader()
            writer.writerows(self.log_data)
        print(f"Tracking log saved: {filepath}")
    
    def get_stats(self) -> dict:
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
        self.is_active = False
        self.lost_frames = 0
        self.kalman.initialized = False
        self.kalman.P = np.eye(4, dtype=np.float32) * 10
        self.position_trail.clear()
        print("Tracker reset")