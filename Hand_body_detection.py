"""
Hand and Body Detection Module for VisuSenseX Project
Real-time hand and pose detection using MediaPipe
Standalone module without integration dependencies

Author: VisuSenseX Team
Date: 2024
Version: 1.0
"""

import cv2
import mediapipe as mp
import numpy as np
import time
from typing import List, Dict, Tuple, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class HandBodyDetector:
    """
    Real-time hand and body detection using MediaPipe
    """
    
    def __init__(self, 
                 enable_hands: bool = True,
                 enable_pose: bool = True,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        """
        Initialize Hand and Body Detector
        
        Args:
            enable_hands: Enable hand detection
            enable_pose: Enable pose detection
            min_detection_confidence: Minimum confidence for detection
            min_tracking_confidence: Minimum confidence for tracking
        """
        try:
            self.enable_hands = enable_hands
            self.enable_pose = enable_pose
            
            # Initialize MediaPipe components
            self.mp_hands = mp.solutions.hands
            self.mp_pose = mp.solutions.pose
            self.mp_drawing = mp.solutions.drawing_utils
            self.mp_drawing_styles = mp.solutions.drawing_styles
            
            # Hand detection setup
            if enable_hands:
                self.hands = self.mp_hands.Hands(
                    static_image_mode=False,
                    max_num_hands=2,
                    min_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence
                )
            
            # Pose detection setup
            if enable_pose:
                self.pose = self.mp_pose.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    smooth_landmarks=True,
                    min_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence
                )
            
            # Performance tracking
            self.frame_count = 0
            self.fps = 0
            self.start_time = time.time()
            
            logger.info("HandBodyDetector initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize HandBodyDetector: {e}")
            raise
    
    def detect_hands_and_pose(self, frame: np.ndarray) -> Dict:
        """
        Detect hands and pose in the given frame
        
        Args:
            frame: Input frame in BGR format
            
        Returns:
            Dictionary containing detection results
        """
        try:
            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            
            results = {
                'hands': [],
                'pose': None,
                'frame_processed': True
            }
            
            # Hand detection
            if self.enable_hands:
                hand_results = self.hands.process(rgb_frame)
                if hand_results.multi_hand_landmarks:
                    for i, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
                        hand_data = {
                            'landmarks': hand_landmarks,
                            'handedness': hand_results.multi_handedness[i].classification[0].label,
                            'confidence': hand_results.multi_handedness[i].classification[0].score,
                            'bbox': self._get_hand_bbox(hand_landmarks, frame.shape)
                        }
                        results['hands'].append(hand_data)
            
            # Pose detection
            if self.enable_pose:
                pose_results = self.pose.process(rgb_frame)
                if pose_results.pose_landmarks:
                    results['pose'] = {
                        'landmarks': pose_results.pose_landmarks,
                        'visibility': [lm.visibility for lm in pose_results.pose_landmarks.landmark],
                        'bbox': self._get_pose_bbox(pose_results.pose_landmarks, frame.shape)
                    }
            
            return results
            
        except Exception as e:
            logger.error(f"Error in hand/pose detection: {e}")
            return {'hands': [], 'pose': None, 'frame_processed': False}
    
    def _get_hand_bbox(self, landmarks, frame_shape) -> Tuple[int, int, int, int]:
        """Calculate bounding box for hand landmarks"""
        try:
            h, w, _ = frame_shape
            x_coords = [lm.x * w for lm in landmarks.landmark]
            y_coords = [lm.y * h for lm in landmarks.landmark]
            
            x_min, x_max = int(min(x_coords)), int(max(x_coords))
            y_min, y_max = int(min(y_coords)), int(max(y_coords))
            
            # Add padding
            padding = 20
            x_min = max(0, x_min - padding)
            y_min = max(0, y_min - padding)
            x_max = min(w, x_max + padding)
            y_max = min(h, y_max + padding)
            
            return (x_min, y_min, x_max - x_min, y_max - y_min)
        except:
            return (0, 0, 0, 0)
    
    def _get_pose_bbox(self, landmarks, frame_shape) -> Tuple[int, int, int, int]:
        """Calculate bounding box for pose landmarks"""
        try:
            h, w, _ = frame_shape
            visible_landmarks = [lm for lm in landmarks.landmark if lm.visibility > 0.5]
            
            if not visible_landmarks:
                return (0, 0, 0, 0)
            
            x_coords = [lm.x * w for lm in visible_landmarks]
            y_coords = [lm.y * h for lm in visible_landmarks]
            
            x_min, x_max = int(min(x_coords)), int(max(x_coords))
            y_min, y_max = int(min(y_coords)), int(max(y_coords))
            
            return (x_min, y_min, x_max - x_min, y_max - y_min)
        except:
            return (0, 0, 0, 0)
    
    def draw_detections(self, frame: np.ndarray, results: Dict) -> np.ndarray:
        """
        Draw hand and pose detections on frame
        
        Args:
            frame: Input frame
            results: Detection results
            
        Returns:
            Frame with drawn detections
        """
        output_frame = frame.copy()
        
        try:
            # Draw hand landmarks
            if results['hands']:
                for hand_data in results['hands']:
                    landmarks = hand_data['landmarks']
                    handedness = hand_data['handedness']
                    confidence = hand_data['confidence']
                    
                    # Draw hand landmarks
                    self.mp_drawing.draw_landmarks(
                        output_frame, landmarks, self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style()
                    )
                    
                    # Draw hand label
                    bbox = hand_data['bbox']
                    if bbox != (0, 0, 0, 0):
                        x, y, w, h = bbox
                        label = f"{handedness}: {confidence:.2f}"
                        cv2.putText(output_frame, label, (x, y - 10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                        cv2.rectangle(output_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Draw pose landmarks
            if results['pose']:
                landmarks = results['pose']['landmarks']
                
                # Draw pose landmarks
                self.mp_drawing.draw_landmarks(
                    output_frame, landmarks, self.mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
                )
                
                # Draw pose bounding box
                bbox = results['pose']['bbox']
                if bbox != (0, 0, 0, 0):
                    x, y, w, h = bbox
                    cv2.rectangle(output_frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                    cv2.putText(output_frame, "Pose", (x, y - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        except Exception as e:
            logger.warning(f"Error drawing detections: {e}")
        
        return output_frame
    
    def calculate_fps(self):
        """Calculate and update FPS"""
        self.frame_count += 1
        if self.frame_count % 30 == 0:
            end_time = time.time()
            self.fps = 30 / (end_time - self.start_time)
            self.start_time = end_time
    
    def get_performance_stats(self) -> Dict:
        """Get performance statistics"""
        return {
            'fps': self.fps,
            'total_frames': self.frame_count
        }
    
    def release(self):
        """Release resources"""
        try:
            if self.enable_hands:
                self.hands.close()
            if self.enable_pose:
                self.pose.close()
            logger.info("HandBodyDetector resources released")
        except Exception as e:
            logger.error(f"Error releasing resources: {e}")


def main():
    """
    Main function to test hand and body detection
    """
    # Initialize detector
    detector = HandBodyDetector()
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    if not cap.isOpened():
        logger.error("Cannot open camera")
        return
    
    logger.info("Starting hand and body detection. Press 'q' to quit, 'h' for help.")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Failed to grab frame")
                continue
            
            # Detect hands and pose
            results = detector.detect_hands_and_pose(frame)
            
            # Draw detections
            output_frame = detector.draw_detections(frame, results)
            
            # Calculate FPS
            detector.calculate_fps()
            stats = detector.get_performance_stats()
            
            # Display information
            cv2.putText(output_frame, f"FPS: {stats['fps']:.1f}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(output_frame, f"Hands: {len(results['hands'])}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(output_frame, f"Pose: {'Yes' if results['pose'] else 'No'}", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display frame
            cv2.imshow('VisuSenseX - Hand & Body Detection', output_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                logger.info("Quit signal received")
                break
            elif key == ord('h'):
                print("\n=== Hand & Body Detection Controls ===")
                print("q - Quit")
                print("h - Show help")
                print("=====================================")
    
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
    finally:
        # Cleanup
        cap.release()
        detector.release()
        cv2.destroyAllWindows()
        logger.info("Hand and body detection application closed successfully")


if __name__ == "__main__":
    main()