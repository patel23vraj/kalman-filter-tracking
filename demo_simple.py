#!/usr/bin/env python3
"""Ultra-simple working demo."""

import cv2
import numpy as np
import sys
import os

def main():
    print("=== Simple Kalman Demo ===")
    
    # Open video
    video_path = "data/test_video.avi"
    if not os.path.exists(video_path):
        print(f"Video not found: {video_path}")
        return 1
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Cannot open video")
        return 1
    
    print("Press 'q' to quit")
    
    # Simple background subtractor
    bg_sub = cv2.createBackgroundSubtractorMOG2(detectShadows=False)
    
    frame_count = 0
    detections = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Background subtraction
        fg_mask = bg_sub.apply(frame)
        
        # Find contours
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Find largest contour
        detection = None
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > 500:
                M = cv2.moments(largest)
                if M['m00'] > 0:
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    detection = (cx, cy)
        
        # Draw detection
        if detection:
            cv2.circle(frame, detection, 10, (0, 255, 0), -1)
            detections.append(detection)
        
        # Draw trail
        if len(detections) > 1:
            for i in range(1, len(detections)):
                cv2.line(frame, detections[i-1], detections[i], (255, 255, 0), 2)
        
        # Show info
        cv2.putText(frame, f"Frame: {frame_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        if detection:
            cv2.putText(frame, f"Detected: {detection}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Simple Tracker', frame)
        
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break
        
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"Processed {frame_count} frames")
    print(f"Detections: {len(detections)}")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())