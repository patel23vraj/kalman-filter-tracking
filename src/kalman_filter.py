"""
Kalman Filter implementation for 2D object tracking.

State vector: [x, y, vx, vy] (position and velocity)
Implements full Kalman filter equations with predict and update steps.
"""

import numpy as np
from typing import Tuple, Optional
import math


class KalmanFilter2D:
    """2D Kalman filter for object tracking with constant velocity model."""
    
    def __init__(self, dt: float = 0.033, process_noise_std: float = 0.1, 
                 measurement_noise_std: float = 10.0):
        """
        Initialize Kalman filter.
        
        Args:
            dt: Time step between predictions
            process_noise_std: Standard deviation of process noise
            measurement_noise_std: Standard deviation of measurement noise
        """
        self.dt = dt
        
        # State vector: [x, y, vx, vy] (4x1)
        self.x = np.zeros((4, 1))
        
        # State transition matrix F (4x4)
        # Constant velocity model: position += velocity * dt
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        # Measurement matrix H (2x4) - we observe position only
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)
        
        # Process noise covariance Q (4x4) - simplified
        q = process_noise_std ** 2
        self.Q = np.eye(4, dtype=np.float32) * q
        
        # Measurement noise covariance R (2x2)
        r = measurement_noise_std ** 2
        self.R = np.eye(2, dtype=np.float32) * r
        
        # Error covariance matrix P (4x4)
        # Initialize with moderate uncertainty
        self.P = np.eye(4, dtype=np.float32) * 10
        
        # Identity matrix for updates
        self.I = np.eye(4, dtype=np.float32)
        
        self.initialized = False
    
    def predict(self) -> None:
        """
        Prediction step: propagate state and covariance forward in time.
        
        Equations:
        x' = F * x
        P' = F * P * F^T + Q
        """
        # Predict state: x' = F * x
        self.x = self.F @ self.x
        
        # Predict covariance: P' = F * P * F^T + Q
        self.P = self.F @ self.P @ self.F.T + self.Q
    
    def update(self, measurement_xy: Tuple[float, float]) -> None:
        """
        Update step: correct prediction with measurement.
        
        Args:
            measurement_xy: Observed (x, y) position
            
        Equations:
        y = z - H * x'  (innovation)
        S = H * P' * H^T + R  (innovation covariance)
        K = P' * H^T * S^-1  (Kalman gain)
        x = x' + K * y  (updated state)
        P = (I - K * H) * P'  (updated covariance)
        """
        # Convert measurement to column vector (2x1)
        z = np.array([[measurement_xy[0]], [measurement_xy[1]]], dtype=np.float32)
        
        # Initialize state with first measurement
        if not self.initialized:
            self.x[0, 0] = measurement_xy[0]
            self.x[1, 0] = measurement_xy[1]
            self.x[2, 0] = 0  # Initial velocity = 0
            self.x[3, 0] = 0
            self.initialized = True
            return
        
        # Innovation: y = z - H * x
        y = z - self.H @ self.x
        
        # Innovation covariance: S = H * P * H^T + R
        S = self.H @ self.P @ self.H.T + self.R
        
        # Kalman gain: K = P * H^T * S^-1
        try:
            K = self.P @ self.H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            # Handle singular matrix - reinitialize covariance
            self.P = np.eye(4, dtype=np.float32) * 100
            return
        
        # Update state: x = x + K * y
        self.x = self.x + K @ y
        
        # Bound state values to prevent explosion
        self.x = np.clip(self.x, -10000, 10000)
        
        # Update covariance: P = (I - K * H) * P
        self.P = (self.I - K @ self.H) @ self.P
        
        # Ensure P remains stable
        if np.any(np.isnan(self.P)) or np.any(np.isinf(self.P)) or np.max(np.abs(self.P)) > 1000:
            self.P = np.eye(4, dtype=np.float32) * 10
    
    def get_state(self) -> Tuple[float, float, float, float]:
        """
        Get current state estimate.
        
        Returns:
            Tuple of (x, y, vx, vy)
        """
        return (float(self.x[0, 0]), float(self.x[1, 0]), 
                float(self.x[2, 0]), float(self.x[3, 0]))
    
    def get_covariance_ellipse(self) -> Tuple[float, float, float, float, float]:
        """
        Get uncertainty ellipse parameters from position covariance.
        
        Returns:
            Tuple of (center_x, center_y, width, height, angle_degrees)
        """
        if not self.initialized:
            return (0, 0, 0, 0, 0)
        
        # Extract position covariance (2x2)
        pos_cov = self.P[:2, :2]
        
        # Eigendecomposition for ellipse parameters
        eigenvals, eigenvecs = np.linalg.eigh(pos_cov)
        
        # Sort eigenvalues and eigenvectors
        order = eigenvals.argsort()[::-1]
        eigenvals = eigenvals[order]
        eigenvecs = eigenvecs[:, order]
        
        # Chi-squared 95% confidence interval scaling
        chi2_95 = 5.991  # 2 DOF, 95% confidence
        
        # Ellipse dimensions (2 * sqrt(eigenvalue * chi2))
        width = 2 * math.sqrt(max(eigenvals[0], 1e-6) * chi2_95)
        height = 2 * math.sqrt(max(eigenvals[1], 1e-6) * chi2_95)
        
        # Ellipse angle (radians to degrees)
        angle = math.atan2(eigenvecs[1, 0], eigenvecs[0, 0]) * 180 / math.pi
        
        return (float(self.x[0, 0]), float(self.x[1, 0]), width, height, angle)