"""
Unit tests for Kalman filter implementation.

Tests prediction, update, and convergence behavior.
"""

import pytest
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from kalman_filter import KalmanFilter2D


class TestKalmanFilter2D:
    """Test cases for KalmanFilter2D class."""
    
    def test_initialization(self):
        """Test Kalman filter initialization."""
        kf = KalmanFilter2D(dt=0.1, process_noise_std=1.0, measurement_noise_std=5.0)
        
        # Check initial state
        assert kf.x.shape == (4, 1)
        assert np.allclose(kf.x, 0)
        assert not kf.initialized
        
        # Check matrices shapes
        assert kf.F.shape == (4, 4)
        assert kf.H.shape == (2, 4)
        assert kf.Q.shape == (4, 4)
        assert kf.R.shape == (2, 2)
        assert kf.P.shape == (4, 4)
    
    def test_state_transition_matrix(self):
        """Test state transition matrix construction."""
        dt = 0.1
        kf = KalmanFilter2D(dt=dt)
        
        expected_F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        assert np.allclose(kf.F, expected_F)
    
    def test_measurement_matrix(self):
        """Test measurement matrix."""
        kf = KalmanFilter2D()
        
        expected_H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])
        
        assert np.allclose(kf.H, expected_H)
    
    def test_first_update_initialization(self):
        """Test that first update initializes state."""
        kf = KalmanFilter2D()
        
        # First measurement should initialize state
        measurement = (100.0, 200.0)
        kf.update(measurement)
        
        assert kf.initialized
        x, y, vx, vy = kf.get_state()
        assert x == 100.0
        assert y == 200.0
        assert vx == 0.0  # Initial velocity should be zero
        assert vy == 0.0
    
    def test_kalman_predict(self):
        """Test prediction step with constant velocity."""
        dt = 0.1
        kf = KalmanFilter2D(dt=dt)
        
        # Initialize with measurement
        kf.update((0.0, 0.0))
        
        # Set known velocity
        kf.x[2, 0] = 5.0  # vx = 5 pixels/frame
        kf.x[3, 0] = 3.0  # vy = 3 pixels/frame
        
        # Predict next state
        kf.predict()
        
        x, y, vx, vy = kf.get_state()
        
        # Position should update: x_new = x_old + vx * dt
        assert abs(x - (0.0 + 5.0 * dt)) < 1e-6
        assert abs(y - (0.0 + 3.0 * dt)) < 1e-6
        
        # Velocity should remain constant
        assert abs(vx - 5.0) < 1e-6
        assert abs(vy - 3.0) < 1e-6
    
    def test_kalman_update(self):
        """Test update step with measurement."""
        kf = KalmanFilter2D(measurement_noise_std=1.0)  # Low noise for predictable results
        
        # Initialize
        kf.update((0.0, 0.0))
        
        # Add some velocity
        kf.x[2, 0] = 5.0
        kf.x[3, 0] = 3.0
        
        # Predict
        kf.predict()
        
        # Update with measurement close to prediction
        predicted_x, predicted_y, _, _ = kf.get_state()
        measurement = (predicted_x + 1.0, predicted_y + 1.0)
        kf.update(measurement)
        
        # State should be corrected toward measurement
        x, y, _, _ = kf.get_state()
        assert x > predicted_x  # Should move toward measurement
        assert y > predicted_y
    
    def test_kalman_convergence(self):
        """Test that filter converges to true trajectory."""
        # True trajectory: object moving at constant velocity (5, 3) pixels/frame
        true_velocity = (5.0, 3.0)
        dt = 0.1
        measurement_noise_std = 2.0
        
        kf = KalmanFilter2D(dt=dt, measurement_noise_std=measurement_noise_std)
        
        # Simulate trajectory with noise
        np.random.seed(42)  # For reproducible results
        
        true_positions = []
        measurements = []
        estimates = []
        
        # Generate true trajectory and noisy measurements
        true_x, true_y = 100.0, 100.0
        
        for i in range(20):
            # True position
            true_x += true_velocity[0] * dt
            true_y += true_velocity[1] * dt
            true_positions.append((true_x, true_y))
            
            # Noisy measurement
            noise_x = np.random.normal(0, measurement_noise_std)
            noise_y = np.random.normal(0, measurement_noise_std)
            measured_x = true_x + noise_x
            measured_y = true_y + noise_y
            measurements.append((measured_x, measured_y))
            
            # Kalman filter step
            kf.predict()
            kf.update((measured_x, measured_y))
            
            # Store estimate
            estimates.append(kf.get_state()[:2])
        
        # After 10+ updates, position error should be < 2 pixels
        final_true_pos = true_positions[-1]
        final_estimate = estimates[-1]
        
        position_error = np.sqrt(
            (final_true_pos[0] - final_estimate[0])**2 + 
            (final_true_pos[1] - final_estimate[1])**2
        )
        
        assert position_error < 2.0, f"Position error {position_error:.2f} > 2.0 pixels"
        
        # Velocity estimate should be close to true velocity
        _, _, est_vx, est_vy = kf.get_state()
        velocity_error = np.sqrt(
            (true_velocity[0] - est_vx)**2 + 
            (true_velocity[1] - est_vy)**2
        )
        
        assert velocity_error < 1.0, f"Velocity error {velocity_error:.2f} > 1.0 pixels/frame"
    
    def test_covariance_ellipse(self):
        """Test covariance ellipse calculation."""
        kf = KalmanFilter2D()
        
        # Before initialization
        ellipse = kf.get_covariance_ellipse()
        assert ellipse == (0, 0, 0, 0, 0)
        
        # After initialization
        kf.update((100.0, 200.0))
        ellipse = kf.get_covariance_ellipse()
        
        # Should return valid ellipse parameters
        center_x, center_y, width, height, angle = ellipse
        assert center_x == 100.0
        assert center_y == 200.0
        assert width > 0
        assert height > 0
        assert -180 <= angle <= 180
    
    def test_singular_matrix_handling(self):
        """Test handling of singular covariance matrices."""
        kf = KalmanFilter2D()
        
        # Initialize
        kf.update((0.0, 0.0))
        
        # Force singular covariance matrix
        kf.P = np.zeros((4, 4))
        
        # Update should handle singular matrix gracefully
        kf.predict()
        kf.update((1.0, 1.0))  # Should not crash
        
        # Covariance should be reset
        assert not np.allclose(kf.P, 0)
    
    def test_nan_handling(self):
        """Test handling of NaN values in covariance."""
        kf = KalmanFilter2D()
        
        # Initialize
        kf.update((0.0, 0.0))
        
        # Force NaN in covariance
        kf.P[0, 0] = np.nan
        
        # Update should handle NaN gracefully
        kf.predict()
        kf.update((1.0, 1.0))
        
        # Covariance should be reset (no NaN values)
        assert not np.any(np.isnan(kf.P))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])