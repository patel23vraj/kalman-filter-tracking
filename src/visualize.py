"""
Visualization functions for object tracking.

Provides drawing functions for measurements, predictions, uncertainty ellipses,
trails, and velocity vectors.
"""

import cv2
import numpy as np
import math
from typing import List, Tuple, Optional


def draw_measurement(frame: np.ndarray, xy: Tuple[float, float], 
                    color: Tuple[int, int, int] = (0, 0, 255), radius: int = 8) -> None:
    """
    Draw measurement point as filled circle.
    
    Args:
        frame: Image to draw on
        xy: (x, y) coordinates
        color: BGR color tuple (default: red)
        radius: Circle radius
    """
    center = (int(xy[0]), int(xy[1]))
    cv2.circle(frame, center, radius, color, -1)
    cv2.circle(frame, center, radius + 2, (255, 255, 255), 2)


def draw_prediction(frame: np.ndarray, xy: Tuple[float, float], 
                   color: Tuple[int, int, int] = (255, 0, 0), size: int = 12) -> None:
    """
    Draw prediction point as cross.
    
    Args:
        frame: Image to draw on
        xy: (x, y) coordinates
        color: BGR color tuple (default: blue)
        size: Cross size
    """
    center = (int(xy[0]), int(xy[1]))
    half_size = size // 2
    
    # Draw cross
    cv2.line(frame, 
             (center[0] - half_size, center[1]), 
             (center[0] + half_size, center[1]), 
             color, 3)
    cv2.line(frame, 
             (center[0], center[1] - half_size), 
             (center[0], center[1] + half_size), 
             color, 3)


def draw_covariance_ellipse(frame: np.ndarray, center: Tuple[float, float], 
                           width: float, height: float, angle: float,
                           color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2) -> None:
    """
    Draw uncertainty ellipse.
    
    Args:
        frame: Image to draw on
        center: (x, y) ellipse center
        width: Ellipse width
        height: Ellipse height
        angle: Rotation angle in degrees
        color: BGR color tuple (default: green)
        thickness: Line thickness
    """
    if width <= 0 or height <= 0:
        return
    
    center_int = (int(center[0]), int(center[1]))
    axes = (int(width / 2), int(height / 2))
    
    cv2.ellipse(frame, center_int, axes, angle, 0, 360, color, thickness)


def draw_trail(frame: np.ndarray, points_list: List[Tuple[float, float]], 
               color: Tuple[int, int, int] = (0, 255, 255), thickness: int = 2) -> None:
    """
    Draw position trail connecting points.
    
    Args:
        frame: Image to draw on
        points_list: List of (x, y) points
        color: BGR color tuple (default: yellow)
        thickness: Line thickness
    """
    if len(points_list) < 2:
        return
    
    # Convert to integer points
    int_points = [(int(p[0]), int(p[1])) for p in points_list]
    
    # Draw lines connecting consecutive points
    for i in range(1, len(int_points)):
        # Fade trail by adjusting alpha (simulate with color intensity)
        alpha = i / len(int_points)
        trail_color = tuple(int(c * alpha) for c in color)
        
        cv2.line(frame, int_points[i-1], int_points[i], trail_color, thickness)


def draw_velocity_arrow(frame: np.ndarray, pos: Tuple[float, float], 
                       velocity: Tuple[float, float], scale: float = 10.0,
                       color: Tuple[int, int, int] = (255, 255, 0), thickness: int = 2) -> None:
    """
    Draw velocity vector as arrow.
    
    Args:
        frame: Image to draw on
        pos: (x, y) starting position
        velocity: (vx, vy) velocity vector
        scale: Scaling factor for arrow length
        color: BGR color tuple (default: cyan)
        thickness: Line thickness
    """
    vx, vy = velocity
    
    # Skip if velocity is too small
    speed = math.sqrt(vx*vx + vy*vy)
    if speed < 0.1:
        return
    
    start_point = (int(pos[0]), int(pos[1]))
    end_point = (int(pos[0] + vx * scale), int(pos[1] + vy * scale))
    
    # Draw arrow line
    cv2.arrowedLine(frame, start_point, end_point, color, thickness, tipLength=0.3)


def draw_info_text(frame: np.ndarray, info_lines: List[str], 
                   position: Tuple[int, int] = (10, 30),
                   font_scale: float = 0.7, color: Tuple[int, int, int] = (255, 255, 255),
                   thickness: int = 2) -> None:
    """
    Draw information text on frame.
    
    Args:
        frame: Image to draw on
        info_lines: List of text lines
        position: (x, y) starting position
        font_scale: Text size scaling
        color: BGR color tuple
        thickness: Text thickness
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    line_height = int(30 * font_scale)
    
    for i, line in enumerate(info_lines):
        y_pos = position[1] + i * line_height
        
        # Draw text background for better visibility
        text_size = cv2.getTextSize(line, font, font_scale, thickness)[0]
        cv2.rectangle(frame, 
                     (position[0] - 5, y_pos - text_size[1] - 5),
                     (position[0] + text_size[0] + 5, y_pos + 5),
                     (0, 0, 0), -1)
        
        # Draw text
        cv2.putText(frame, line, (position[0], y_pos), font, font_scale, color, thickness)


def draw_fps(frame: np.ndarray, fps: float, position: Tuple[int, int] = (10, 30)) -> None:
    """
    Draw FPS counter.
    
    Args:
        frame: Image to draw on
        fps: Frames per second
        position: (x, y) text position
    """
    fps_text = f"FPS: {fps:.1f}"
    draw_info_text(frame, [fps_text], position)


def save_annotated_frame(frame: np.ndarray, filepath: str) -> bool:
    """
    Save annotated frame to file.
    
    Args:
        frame: Image to save
        filepath: Output file path
        
    Returns:
        True if successful, False otherwise
    """
    try:
        success = cv2.imwrite(filepath, frame)
        if success:
            print(f"Annotated frame saved: {filepath}")
        return success
    except Exception as e:
        print(f"Error saving frame: {e}")
        return False


def create_debug_view(frame: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Create debug view with original frame and detection mask.
    
    Args:
        frame: Original BGR frame
        mask: Detection mask (grayscale)
        
    Returns:
        Combined debug image
    """
    if mask is None:
        return frame.copy()
    
    # Resize mask to match frame if needed
    if mask.shape[:2] != frame.shape[:2]:
        mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
    
    # Convert mask to 3-channel
    mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    
    # Create side-by-side view
    debug_frame = np.hstack([frame, mask_colored])
    
    # Add labels
    cv2.putText(debug_frame, "Original", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(debug_frame, "Detection Mask", (frame.shape[1] + 10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    return debug_frame


def draw_detection_stats(frame: np.ndarray, stats: dict, 
                        position: Optional[Tuple[int, int]] = None) -> None:
    """
    Draw tracking statistics on frame.
    
    Args:
        frame: Image to draw on
        stats: Statistics dictionary from tracker
        position: (x, y) starting position
    """
    if not stats:
        return
    
    if position is None:
        position = (10, frame.shape[0] - 100)
    
    info_lines = [
        f"Frames: {stats.get('total_frames', 0)}",
        f"Detections: {stats.get('detected_frames', 0)}",
        f"Rate: {stats.get('detection_rate', 0):.1%}",
        f"Lost: {stats.get('current_lost_frames', 0)}/{stats.get('max_lost_frames', 0)}"
    ]
    
    draw_info_text(frame, info_lines, position, font_scale=0.6)