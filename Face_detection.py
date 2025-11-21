import cv2
import mediapipe as mp
import numpy as np
import time
from typing import List, Dict, Tuple, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FaceDetector:
    """
    Enhanced Face Detection class using MediaPipe for real-time face detection
    with additional features and optimization for future modules integration
    """
    
    def __init__(self, 
                 model_selection: int = 0, 
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 enable_landmarks: bool = False):
        """
        Initialize MediaPipe Face Detection with optimized parameters
        
        Args:
            model_selection: 0 for short-range, 1 for long-range detection
            min_detection_confidence: Minimum confidence for detection
            min_tracking_confidence: Minimum confidence for tracking
            enable_landmarks: Enable facial landmarks for future emotion detection
        """
        try:
            # Initialize MediaPipe Face Detection
            self.mp_face_detection = mp.solutions.face_detection
            self.mp_drawing = mp.solutions.drawing_utils
            self.mp_drawing_styles = mp.solutions.drawing_styles
            
            # Face Detection model configuration
            self.face_detection = self.mp_face_detection.FaceDetection(
                model_selection=model_selection,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
            
            # Optional: Initialize face landmarks for future emotion detection
            self.enable_landmarks = enable_landmarks
            if enable_landmarks:
                self.mp_face_mesh = mp.solutions.face_mesh
                self.face_mesh = self.mp_face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=10,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5
                )
            
            # Performance tracking
            self.frame_count = 0
            self.fps = 0
            self.start_time = time.time()
            
            # Detection history for smoothing
            self.detection_history = []
            self.max_history_size = 5
            
            logger.info("FaceDetector initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize FaceDetector: {e}")
            raise
    
    def detect_faces(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect faces in the given frame with enhanced features
        
        Args:
            frame: Input frame in BGR format
            
        Returns:
            List of dictionaries containing face detection results
        """
        try:
            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            
            # Perform face detection
            results = self.face_detection.process(rgb_frame)
            
            detected_faces = []
            
            if results.detections:
                for detection in results.detections:
                    # Extract bounding box and confidence
                    bbox = detection.location_data.relative_bounding_box
                    confidence = detection.score[0]
                    
                    # Convert relative coordinates to absolute pixel values
                    h, w, _ = frame.shape
                    x_min = int(bbox.xmin * w)
                    y_min = int(bbox.ymin * h)
                    width = int(bbox.width * w)
                    height = int(bbox.height * h)
                    
                    # Calculate center point for future pose estimation
                    center_x = x_min + width // 2
                    center_y = y_min + height // 2
                    
                    face_data = {
                        'bbox': (x_min, y_min, width, height),
                        'confidence': float(confidence),
                        'center': (center_x, center_y),
                        'area': width * height,  # For size-based filtering
                        'landmarks': None
                    }
                    
                    # Optional: Extract facial landmarks for emotion detection
                    if self.enable_landmarks:
                        face_data['landmarks'] = self._extract_landmarks(rgb_frame, face_data)
                    
                    detected_faces.append(face_data)
            
            # Update detection history for smoothing
            self._update_detection_history(detected_faces)
            
            return detected_faces
            
        except Exception as e:
            logger.error(f"Error in face detection: {e}")
            return []
    
    def _extract_landmarks(self, rgb_frame: np.ndarray, face_data: Dict) -> Optional[List]:
        """
        Extract facial landmarks for emotion detection (future use)
        
        Args:
            rgb_frame: RGB frame
            face_data: Face detection data
            
        Returns:
            List of landmark coordinates or None
        """
        try:
            if not self.enable_landmarks:
                return None
                
            landmark_results = self.face_mesh.process(rgb_frame)
            if landmark_results.multi_face_landmarks:
                landmarks = []
                for landmark in landmark_results.multi_face_landmarks[0].landmark:
                    landmarks.append((landmark.x, landmark.y, landmark.z))
                return landmarks
            return None
        except Exception as e:
            logger.warning(f"Could not extract landmarks: {e}")
            return None
    
    def _update_detection_history(self, current_detections: List[Dict]):
        """Update detection history for smoothing and tracking"""
        self.detection_history.append(current_detections)
        if len(self.detection_history) > self.max_history_size:
            self.detection_history.pop(0)
    
    def draw_detections(self, frame: np.ndarray, faces: List[Dict], 
                       show_confidence: bool = True,
                       show_center: bool = False,
                       show_id: bool = False) -> np.ndarray:
        """
        Enhanced drawing function with multiple visualization options
        
        Args:
            frame: Input frame to draw on
            faces: List of detected faces
            show_confidence: Display confidence score
            show_center: Display center point
            show_id: Display face ID for tracking
            
        Returns:
            Frame with drawn detections
        """
        output_frame = frame.copy()
        
        for i, face in enumerate(faces):
            x, y, w, h = face['bbox']
            confidence = face['confidence']
            
            # Dynamic color based on confidence
            color_intensity = int(confidence * 255)
            color = (0, color_intensity, 255 - color_intensity)  # Red to Green
            
            # Draw bounding box
            cv2.rectangle(output_frame, (x, y), (x + w, y + h), color, 2)
            
            # Draw confidence score
            if show_confidence:
                confidence_text = f'{confidence:.2%}'
                cv2.putText(output_frame, confidence_text, 
                           (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Draw center point
            if show_center:
                center_x, center_y = face['center']
                cv2.circle(output_frame, (center_x, center_y), 3, color, -1)
            
            # Draw face ID
            if show_id:
                cv2.putText(output_frame, f'ID: {i}', 
                           (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return output_frame
    
    def calculate_fps(self):
        """Calculate and update FPS"""
        self.frame_count += 1
        if self.frame_count % 30 == 0:  # Update FPS every 30 frames
            end_time = time.time()
            self.fps = 30 / (end_time - self.start_time)
            self.start_time = end_time
    
    def get_performance_stats(self) -> Dict:
        """Get performance statistics"""
        return {
            'fps': self.fps,
            'total_frames': self.frame_count,
            'detection_history_size': len(self.detection_history)
        }
    
    def release(self):
        """Release resources"""
        try:
            self.face_detection.close()
            if self.enable_landmarks:
                self.face_mesh.close()
            logger.info("FaceDetector resources released")
        except Exception as e:
            logger.error(f"Error releasing resources: {e}")


class CameraManager:
    """
    Camera management class for handling different video sources
    """
    
    def __init__(self, camera_id: int = 0, frame_width: int = 640, frame_height: int = 480):
        self.camera_id = camera_id
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.cap = None
    
    def initialize_camera(self) -> bool:
        """Initialize camera with error handling"""
        try:
            self.cap = cv2.VideoCapture(self.camera_id)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            if not self.cap.isOpened():
                logger.error("Cannot open camera")
                return False
            
            logger.info(f"Camera {self.camera_id} initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Camera initialization failed: {e}")
            return False
    
    def read_frame(self) -> Optional[np.ndarray]:
        """Read frame from camera with error handling"""
        if self.cap is None:
            return None
        
        ret, frame = self.cap.read()
        if not ret:
            logger.warning("Failed to grab frame")
            return None
        
        return frame
    
    def release(self):
        """Release camera resources"""
        if self.cap is not None:
            self.cap.release()
            logger.info("Camera resources released")


def main():
    """
    Main function to run the enhanced face detection system
    """
    # Initialize components
    camera_manager = CameraManager(camera_id=0)
    face_detector = FaceDetector(
        model_selection=0,
        min_detection_confidence=0.5,
        enable_landmarks=False  # Set to True for emotion detection features
    )
    
    # Initialize camera
    if not camera_manager.initialize_camera():
        logger.error("Failed to initialize camera. Exiting.")
        return
    
    logger.info("Starting real-time face detection. Press 'q' to quit, 'h' for help.")
    
    try:
        while True:
            # Read frame
            frame = camera_manager.read_frame()
            if frame is None:
                logger.warning("No frame received. Skipping.")
                continue
            
            # Detect faces
            faces = face_detector.detect_faces(frame)
            
            # Draw detections with enhanced visualization
            output_frame = face_detector.draw_detections(
                frame, faces, 
                show_confidence=True,
                show_center=True,
                show_id=True
            )
            
            # Calculate and display FPS
            face_detector.calculate_fps()
            stats = face_detector.get_performance_stats()
            
            # Display information overlay
            cv2.putText(output_frame, f"FPS: {stats['fps']:.1f}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(output_frame, f"Faces: {len(faces)}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display frame
            cv2.imshow('Enhanced Face Detection', output_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                logger.info("Quit signal received")
                break
            elif key == ord('h'):
                print("\n=== Controls ===")
                print("q - Quit")
                print("h - Show this help")
                print("================")
    
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
    finally:
        # Cleanup
        camera_manager.release()
        face_detector.release()
        cv2.destroyAllWindows()
        logger.info("Application closed successfully")


if __name__ == "__main__":
    main()