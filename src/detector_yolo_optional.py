"""
OPTIONAL: YOLO-based object detector using ultralytics.

This detector requires additional dependencies:
pip install torch ultralytics

Provides wrapper around YOLOv8 for object detection.
"""

from typing import Optional, Tuple
import numpy as np

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


class YOLODetector:
    """YOLO-based object detector (OPTIONAL - requires ultralytics)."""
    
    def __init__(self, model_name: str = 'yolov8n.pt', confidence: float = 0.5):
        """
        Initialize YOLO detector.
        
        Args:
            model_name: YOLO model name (yolov8n.pt, yolov8s.pt, etc.)
            confidence: Detection confidence threshold
            
        Raises:
            ImportError: If ultralytics is not installed
        """
        if not YOLO_AVAILABLE:
            raise ImportError(
                "YOLO detector requires ultralytics. Install with:\n"
                "pip install torch ultralytics"
            )
        
        self.model = YOLO(model_name)
        self.confidence = confidence
        
        # COCO class names for filtering
        self.coco_classes = {
            0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane',
            5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light',
            # Add more as needed...
        }
    
    def detect(self, frame: np.ndarray, class_filter: str = 'person') -> Optional[Tuple[float, float]]:
        """
        Detect objects in frame and return centroid of best match.
        
        Args:
            frame: Input BGR image
            class_filter: COCO class name to filter detections
            
        Returns:
            (x, y) centroid coordinates or None if no detection
        """
        if not YOLO_AVAILABLE:
            return None
        
        try:
            # Run inference
            results = self.model(frame, verbose=False)
            
            if not results or len(results) == 0:
                return None
            
            # Get first result
            result = results[0]
            
            if result.boxes is None or len(result.boxes) == 0:
                return None
            
            # Filter detections by class and confidence
            best_detection = None
            best_confidence = 0
            
            for box in result.boxes:
                # Get class ID and confidence
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                
                # Check if class matches filter and confidence threshold
                if (class_id in self.coco_classes and 
                    self.coco_classes[class_id] == class_filter and
                    confidence >= self.confidence and
                    confidence > best_confidence):
                    
                    best_detection = box
                    best_confidence = confidence
            
            if best_detection is None:
                return None
            
            # Get bounding box coordinates (xyxy format)
            x1, y1, x2, y2 = best_detection.xyxy[0].cpu().numpy()
            
            # Calculate center point
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            
            return (float(cx), float(cy))
            
        except Exception as e:
            print(f"YOLO detection error: {e}")
            return None
    
    def get_all_detections(self, frame: np.ndarray) -> list:
        """
        Get all detections with bounding boxes and classes.
        
        Args:
            frame: Input BGR image
            
        Returns:
            List of detection dictionaries
        """
        if not YOLO_AVAILABLE:
            return []
        
        try:
            results = self.model(frame, verbose=False)
            
            if not results or len(results) == 0:
                return []
            
            result = results[0]
            
            if result.boxes is None:
                return []
            
            detections = []
            
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                if confidence >= self.confidence:
                    detections.append({
                        'class_id': class_id,
                        'class_name': self.coco_classes.get(class_id, 'unknown'),
                        'confidence': confidence,
                        'bbox': (float(x1), float(y1), float(x2), float(y2)),
                        'center': ((x1 + x2) / 2, (y1 + y2) / 2)
                    })
            
            return detections
            
        except Exception as e:
            print(f"YOLO detection error: {e}")
            return []


# Fallback detector when YOLO is not available
class YOLODetectorFallback:
    """Fallback detector when ultralytics is not installed."""
    
    def __init__(self, *args, **kwargs):
        print("WARNING: YOLO detector not available. Install with: pip install torch ultralytics")
    
    def detect(self, frame: np.ndarray, class_filter: str = 'person') -> Optional[Tuple[float, float]]:
        return None
    
    def get_all_detections(self, frame: np.ndarray) -> list:
        return []


# Use fallback if YOLO not available
if not YOLO_AVAILABLE:
    YOLODetector = YOLODetectorFallback