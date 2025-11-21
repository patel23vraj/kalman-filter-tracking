"""
Baseline object detector using OpenCV background subtraction and color filtering.

Provides two detection modes:
1. Background subtraction with MOG2
2. HSV color thresholding
"""

import cv2
import numpy as np
from typing import Optional, Tuple


class BaselineDetector:
    """Baseline object detector using OpenCV techniques."""
    
    def __init__(self, mode: str = 'background', hsv_range: Optional[Tuple] = None):
        """
        Initialize detector.
        
        Args:
            mode: 'background' for MOG2 or 'color' for HSV thresholding
            hsv_range: Tuple of (h_low, s_low, v_low, h_high, s_high, v_high)
        """
        self.mode = mode
        
        if mode == 'background':
            # MOG2 background subtractor parameters
            self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=500,
                varThreshold=16,
                detectShadows=False
            )
            
            # Morphological operations kernel
            self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            
        elif mode == 'color':
            # Default HSV range for blue objects
            if hsv_range is None:
                hsv_range = (100, 100, 100, 130, 255, 255)
            
            self.hsv_lower = np.array([hsv_range[0], hsv_range[1], hsv_range[2]])
            self.hsv_upper = np.array([hsv_range[3], hsv_range[4], hsv_range[5]])
            
            # Morphological operations kernel
            self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        
        # Minimum contour area to filter noise
        self.min_contour_area = 500
        
        # Frame counter for background subtractor warmup
        self.frame_count = 0
    
    def detect(self, frame: np.ndarray) -> Optional[Tuple[float, float]]:
        """
        Detect object in frame and return centroid.
        
        Args:
            frame: Input BGR image
            
        Returns:
            (x, y) centroid coordinates or None if no detection
        """
        self.frame_count += 1
        
        if self.mode == 'background':
            return self._detect_background(frame)
        elif self.mode == 'color':
            return self._detect_color(frame)
        else:
            raise ValueError(f"Unknown detection mode: {self.mode}")
    
    def _detect_background(self, frame: np.ndarray) -> Optional[Tuple[float, float]]:
        """Background subtraction detection."""
        # Apply background subtraction
        fg_mask = self.bg_subtractor.apply(frame)
        
        # Skip first few frames for background model to stabilize
        if self.frame_count < 30:
            return None
        
        # Morphological operations to clean up mask
        # Opening: erosion followed by dilation (removes noise)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.kernel)
        
        # Closing: dilation followed by erosion (fills holes)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernel)
        
        return self._find_largest_contour(fg_mask)
    
    def _detect_color(self, frame: np.ndarray) -> Optional[Tuple[float, float]]:
        """HSV color thresholding detection."""
        # Convert BGR to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create mask for specified color range
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        
        # Morphological operations to clean up mask
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        
        return self._find_largest_contour(mask)
    
    def _find_largest_contour(self, mask: np.ndarray) -> Optional[Tuple[float, float]]:
        """Find largest contour and return its centroid."""
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # Filter contours by area and find largest
        valid_contours = [c for c in contours if cv2.contourArea(c) > self.min_contour_area]
        
        if not valid_contours:
            return None
        
        # Get largest contour
        largest_contour = max(valid_contours, key=cv2.contourArea)
        
        # Calculate centroid using moments
        M = cv2.moments(largest_contour)
        
        if M['m00'] == 0:
            return None
        
        cx = M['m10'] / M['m00']
        cy = M['m01'] / M['m00']
        
        return (float(cx), float(cy))
    
    def get_debug_mask(self, frame: np.ndarray) -> np.ndarray:
        """Get debug visualization of detection mask."""
        if self.mode == 'background':
            fg_mask = self.bg_subtractor.apply(frame.copy())
            if self.frame_count >= 30:
                fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.kernel)
                fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernel)
            return fg_mask
        
        elif self.mode == 'color':
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
            return mask
        
        return np.zeros(frame.shape[:2], dtype=np.uint8)