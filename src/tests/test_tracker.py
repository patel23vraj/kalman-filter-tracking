"""
Unit tests for object tracker implementation.

Tests tracking with detections, occlusions, and reset behavior.
"""

import pytest
import numpy as np
import sys
import os
from unittest.mock import Mock

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from kalman_filter import KalmanFilter2D
from tracker import ObjectTracker


class MockDetector:
    """Mock detector for testing."""
    
    def __init__(self, detections=None):
        """
        Initialize mock detector.
        
        Args:
            detections: List of (x, y) tuples or None values
        """
        self.detections = detections or []
        self.call_count = 0
    
    def detect(self, frame):
        """Return next detection in sequence."""
        if self.call_count < len(self.detections):
            detection = self.detections[self.call_count]
        else:
            detection = None
        
        self.call_count += 1
        return detection


class TestObjectTracker:
    """Test cases for ObjectTracker class."""
    
    def test_initialization(self):
        """Test tracker initialization."""
        kalman = KalmanFilter2D()
        detector = MockDetector()
        tracker = ObjectTracker(kalman, detector, max_lost=5)
        
        assert not tracker.is_active
        assert tracker.lost_frames == 0
        assert tracker.frame_count == 0
        assert tracker.max_lost == 5
        assert len(tracker.log_data) == 0
        assert len(tracker.position_trail) == 0
    
    def test_tracker_with_detections(self):
        """Test tracker when all frames have detections."""
        kalman = KalmanFilter2D(dt=0.1)
        
        # Create sequence of detections moving right
        detections = [(100 + i*5, 200) for i in range(10)]
        detector = MockDetector(detections)
        
        tracker = ObjectTracker(kalman, detector, max_lost=5)
        
        # Create dummy frames
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Process all frames
        results = []
        for i in range(10):
            measurement, prediction, detected = tracker.update(dummy_frame)
            results.append((measurement, prediction, detected))
        
        # All frames should have detections
        assert all(result[2] for result in results)  # All detected
        assert tracker.is_active
        assert tracker.lost_frames == 0
        
        # Check that measurements match expected detections
        for i, (measurement, _, detected) in enumerate(results):
            if detected:
                expected = detections[i]
                assert abs(measurement[0] - expected[0]) < 1e-6
                assert abs(measurement[1] - expected[1]) < 1e-6
        
        # Check log data
        assert len(tracker.log_data) == 10
        assert all(entry['detected'] for entry in tracker.log_data)
        
        # Check position trail
        assert len(tracker.position_trail) > 0
    
    def test_tracker_with_occlusion(self):
        """Test tracker with 5 consecutive frames missing, then recovery."""
        kalman = KalmanFilter2D(dt=0.1)
        
        # Create detection sequence: 5 detections, 5 missing, 5 detections
        detections = []
        
        # First 5 detections
        for i in range(5):
            detections.append((100 + i*5, 200))
        
        # 5 missing detections (None)
        for i in range(5):
            detections.append(None)
        
        # 5 recovery detections
        for i in range(5):
            detections.append((100 + (10+i)*5, 200))
        
        detector = MockDetector(detections)
        tracker = ObjectTracker(kalman, detector, max_lost=10)  # Allow longer occlusion
        
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Process all frames
        results = []
        for i in range(15):
            measurement, prediction, detected = tracker.update(dummy_frame)
            results.append((measurement, prediction, detected))
        
        # Check detection pattern
        detected_flags = [result[2] for result in results]
        
        # First 5 should be detected
        assert all(detected_flags[:5])
        
        # Next 5 should be missing
        assert not any(detected_flags[5:10])
        
        # Last 5 should be detected (recovery)
        assert all(detected_flags[10:15])
        
        # Tracker should still be active (within max_lost limit)
        assert tracker.is_active
        
        # Lost frames should be reset after recovery
        assert tracker.lost_frames == 0
        
        # Check that predictions continue during occlusion
        for i in range(5, 10):  # Occlusion period
            _, prediction, detected = results[i]
            assert not detected
            assert prediction is not None  # Should still have predictions
    
    def test_tracker_reset(self):
        """Test tracker reset when lost > max_lost."""
        kalman = KalmanFilter2D(dt=0.1)
        
        # Create detection sequence: 3 detections, then 12 missing (> max_lost)
        detections = [(100, 200), (105, 200), (110, 200)]
        detections.extend([None] * 12)  # 12 missing frames
        
        detector = MockDetector(detections)
        tracker = ObjectTracker(kalman, detector, max_lost=10)
        
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Process frames
        for i in range(15):
            measurement, prediction, detected = tracker.update(dummy_frame)
        
        # Tracker should be inactive after exceeding max_lost
        assert not tracker.is_active
        assert tracker.lost_frames == 0  # Should be reset
        
        # Kalman filter should be reset
        assert not tracker.kalman.initialized
    
    def test_get_velocity(self):
        """Test velocity estimation."""
        kalman = KalmanFilter2D(dt=0.1)
        
        # Create detections with known velocity
        detections = [(100 + i*5, 200 + i*3) for i in range(10)]  # vx=50, vy=30 pixels/sec
        detector = MockDetector(detections)
        
        tracker = ObjectTracker(kalman, detector)
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Process several frames to let filter converge
        for i in range(10):
            tracker.update(dummy_frame)
        
        vx, vy = tracker.get_velocity()
        
        # Velocity should be approximately correct (allowing for filter convergence)
        expected_vx = 5.0 / 0.1  # 5 pixels per frame / 0.1 sec per frame
        expected_vy = 3.0 / 0.1  # 3 pixels per frame / 0.1 sec per frame
        
        assert abs(vx - expected_vx) < 10  # Allow some error for filter convergence
        assert abs(vy - expected_vy) < 10
    
    def test_get_covariance_ellipse(self):
        """Test covariance ellipse retrieval."""
        kalman = KalmanFilter2D()
        detector = MockDetector([(100, 200)])
        tracker = ObjectTracker(kalman, detector)
        
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Before any updates
        ellipse = tracker.get_covariance_ellipse()
        assert ellipse == (0, 0, 0, 0, 0)
        
        # After update
        tracker.update(dummy_frame)
        ellipse = tracker.get_covariance_ellipse()
        
        center_x, center_y, width, height, angle = ellipse
        assert center_x == 100
        assert center_y == 200
        assert width > 0
        assert height > 0
    
    def test_get_trail(self):
        """Test position trail tracking."""
        kalman = KalmanFilter2D()
        detections = [(100 + i*5, 200) for i in range(5)]
        detector = MockDetector(detections)
        
        tracker = ObjectTracker(kalman, detector)
        tracker.max_trail_length = 3  # Limit trail length
        
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Process frames
        for i in range(5):
            tracker.update(dummy_frame)
        
        trail = tracker.get_trail()
        
        # Trail should be limited to max_trail_length
        assert len(trail) <= 3
        
        # Trail should contain recent positions
        assert len(trail) > 0
    
    def test_save_log(self):
        """Test CSV log saving."""
        import tempfile
        import os
        import pandas as pd
        
        kalman = KalmanFilter2D()
        detections = [(100, 200), (105, 205), None, (115, 215)]
        detector = MockDetector(detections)
        
        tracker = ObjectTracker(kalman, detector)
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Process frames
        for i in range(4):
            tracker.update(dummy_frame)
        
        # Save log to temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            temp_path = f.name
        
        try:
            tracker.save_log(temp_path)
            
            # Verify file was created and has correct content
            assert os.path.exists(temp_path)
            
            # Read back and verify
            df = pd.read_csv(temp_path)
            
            assert len(df) == 4
            assert list(df.columns) == ['frame', 'timestamp', 'measured_x', 'measured_y', 
                                       'predicted_x', 'predicted_y', 'detected']
            
            # Check detection flags
            expected_detected = [True, True, False, True]
            assert list(df['detected']) == expected_detected
            
        finally:
            # Clean up
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def test_get_stats(self):
        """Test tracking statistics."""
        kalman = KalmanFilter2D()
        detections = [(100, 200), (105, 205), None, (115, 215), None, None]
        detector = MockDetector(detections)
        
        tracker = ObjectTracker(kalman, detector, max_lost=5)
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Process frames
        for i in range(6):
            tracker.update(dummy_frame)
        
        stats = tracker.get_stats()
        
        assert stats['total_frames'] == 6
        assert stats['detected_frames'] == 3  # 3 detections, 3 missing
        assert abs(stats['detection_rate'] - 0.5) < 1e-6  # 50% detection rate
        assert stats['max_lost_frames'] == 5
        assert stats['current_lost_frames'] == 2  # Currently lost for 2 frames
        assert stats['is_active'] == True  # Still within max_lost limit
    
    def test_reset_method(self):
        """Test manual tracker reset."""
        kalman = KalmanFilter2D()
        detections = [(100, 200), (105, 205)]
        detector = MockDetector(detections)
        
        tracker = ObjectTracker(kalman, detector)
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Process frames to activate tracker
        for i in range(2):
            tracker.update(dummy_frame)
        
        assert tracker.is_active
        assert len(tracker.position_trail) > 0
        
        # Reset tracker
        tracker.reset()
        
        assert not tracker.is_active
        assert tracker.lost_frames == 0
        assert not tracker.kalman.initialized
        assert len(tracker.position_trail) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])