"""
Utility functions for the tracking system.

Includes seed setting, directory creation, video download, and HSV parsing.
"""

import os
import random
import numpy as np
import urllib.request
import hashlib
from typing import List, Tuple, Optional


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    print(f"Random seed set to {seed}")


def ensure_dirs(paths: List[str]) -> None:
    """
    Create directories if they don't exist.
    
    Args:
        paths: List of directory paths to create
    """
    for path in paths:
        os.makedirs(path, exist_ok=True)
        print(f"Directory ensured: {path}")


def download_sample_video(output_path: str, 
                         url: str = "https://sample-videos.com/zip/10/mp4/SampleVideo_1280x720_1mb.mp4") -> bool:
    """
    Download sample video for testing.
    
    Args:
        output_path: Local file path to save video
        url: Video URL to download
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # Create output directory if needed
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Check if file already exists
        if os.path.exists(output_path):
            print(f"Sample video already exists: {output_path}")
            return True
        
        print(f"Downloading sample video from {url}")
        print(f"Saving to: {output_path}")
        
        # Download with progress
        def progress_hook(block_num, block_size, total_size):
            if total_size > 0:
                percent = min(100, (block_num * block_size * 100) // total_size)
                print(f"\rDownload progress: {percent}%", end="", flush=True)
        
        urllib.request.urlretrieve(url, output_path, progress_hook)
        print(f"\nDownload completed: {output_path}")
        
        # Verify file exists and has reasonable size
        if os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
            return True
        else:
            print("Downloaded file appears to be invalid")
            return False
            
    except Exception as e:
        print(f"Error downloading sample video: {e}")
        print("You can manually place a video file at the specified path")
        return False


def parse_hsv_range(hsv_string: str) -> Tuple[int, int, int, int, int, int]:
    """
    Parse HSV range string.
    
    Args:
        hsv_string: Comma-separated HSV values "H_low,S_low,V_low,H_high,S_high,V_high"
        
    Returns:
        Tuple of (h_low, s_low, v_low, h_high, s_high, v_high)
        
    Raises:
        ValueError: If string format is invalid
    """
    try:
        values = [int(x.strip()) for x in hsv_string.split(',')]
        
        if len(values) != 6:
            raise ValueError("HSV range must have exactly 6 values")
        
        # Validate HSV ranges
        for i, val in enumerate(values):
            if i % 3 == 0:  # H values
                if not (0 <= val <= 179):
                    raise ValueError(f"H value {val} must be in range [0, 179]")
            else:  # S, V values
                if not (0 <= val <= 255):
                    raise ValueError(f"S/V value {val} must be in range [0, 255]")
        
        # Ensure low <= high for each channel
        if values[0] > values[3] or values[1] > values[4] or values[2] > values[5]:
            raise ValueError("Low values must be <= high values")
        
        return tuple(values)
        
    except Exception as e:
        raise ValueError(f"Invalid HSV range format: {e}")


def calculate_file_hash(filepath: str) -> Optional[str]:
    """
    Calculate MD5 hash of file.
    
    Args:
        filepath: Path to file
        
    Returns:
        MD5 hash string or None if error
    """
    try:
        hash_md5 = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except Exception as e:
        print(f"Error calculating hash: {e}")
        return None


def get_video_info(filepath: str) -> dict:
    """
    Get basic video information using OpenCV.
    
    Args:
        filepath: Path to video file
        
    Returns:
        Dictionary with video properties
    """
    try:
        import cv2
        
        cap = cv2.VideoCapture(filepath)
        
        if not cap.isOpened():
            return {"error": "Could not open video file"}
        
        info = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "duration": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS)
        }
        
        cap.release()
        return info
        
    except Exception as e:
        return {"error": str(e)}


def create_test_video(output_path: str, duration: int = 10, fps: int = 30) -> bool:
    """
    Create a simple test video with moving circle.
    
    Args:
        output_path: Output video file path
        duration: Video duration in seconds
        fps: Frames per second
        
    Returns:
        True if successful, False otherwise
    """
    try:
        import cv2
        
        # Video properties
        width, height = 640, 480
        total_frames = duration * fps
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"Creating test video: {output_path}")
        
        for frame_num in range(total_frames):
            # Create blank frame
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            
            # Moving circle parameters
            t = frame_num / fps  # Time in seconds
            x = int(width * 0.2 + (width * 0.6) * (t / duration))
            y = int(height * 0.5 + 50 * np.sin(2 * np.pi * t))
            
            # Draw moving circle
            cv2.circle(frame, (x, y), 20, (0, 255, 0), -1)
            
            # Add frame number
            cv2.putText(frame, f"Frame {frame_num}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            out.write(frame)
            
            # Progress indicator
            if frame_num % (total_frames // 10) == 0:
                print(f"Progress: {frame_num}/{total_frames}")
        
        out.release()
        print(f"Test video created: {output_path}")
        return True
        
    except Exception as e:
        print(f"Error creating test video: {e}")
        return False


def format_time(seconds: float) -> str:
    """
    Format time in seconds to readable string.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {minutes}m {secs:.1f}s"


def validate_webcam(index: int) -> bool:
    """
    Check if webcam is available.
    
    Args:
        index: Webcam index
        
    Returns:
        True if webcam is available, False otherwise
    """
    try:
        import cv2
        
        cap = cv2.VideoCapture(index)
        
        if not cap.isOpened():
            return False
        
        # Try to read a frame
        ret, frame = cap.read()
        cap.release()
        
        return ret and frame is not None
        
    except Exception:
        return False