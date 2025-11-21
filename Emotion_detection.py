"""
Emotion Detection Module for VisuSenseX Project
Real-time multi-face emotion detection using facial landmarks and rule-based logic
Seamlessly integrates with face detection and hand/body detection modules

Author: VisuSenseX Team
Date: 2024
Version: 1.0
"""

import cv2
import numpy as np
import math
from typing import List, Dict, Tuple, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EmotionDetector:
    """
    Real-time emotion detection using facial landmarks analysis
    Uses rule-based logic for fast performance and low latency
    """
    
    # Emotion color mapping for visualization
    EMOTION_COLORS = {
        'happy': (0, 255, 0),      # Green
        'neutral': (255, 255, 255), # White
        'sad': (255, 0, 0),        # Blue
        'angry': (0, 0, 255),      # Red
        'surprised': (0, 255, 255), # Yellow
        'fearful': (128, 0, 128),   # Purple
        'disgusted': (0, 128, 128)  # Olive
    }
    
    def __init__(self, 
                 confidence_threshold: float = 0.6,
                 enable_visualization: bool = True):
        """
        Initialize Emotion Detector
        
        Args:
            confidence_threshold: Minimum confidence to accept emotion prediction
            enable_visualization: Enable visualization features
        """
        self.confidence_threshold = confidence_threshold
        self.enable_visualization = enable_visualization
        
        # Emotion thresholds (tuned for rule-based detection)
        self.thresholds = {
            'mouth_open_ratio': 0.3,
            'eyebrow_raise_threshold': 0.1,
            'mouth_corner_threshold': 0.05,
            'eye_open_ratio': 0.2,
            'jaw_drop_threshold': 0.15
        }
        
        # MediaPipe landmark indices for facial features
        self.LANDMARK_INDICES = {
            # Left eye
            'left_eye_outer': 33,
            'left_eye_inner': 133,
            'left_eye_top': 159,
            'left_eye_bottom': 145,
            
            # Right eye
            'right_eye_outer': 362,
            'right_eye_inner': 263,
            'right_eye_top': 386,
            'right_eye_bottom': 374,
            
            # Eyebrows
            'left_eyebrow_inner': 65,
            'left_eyebrow_outer': 55,
            'right_eyebrow_inner': 295,
            'right_eyebrow_outer': 285,
            
            # Mouth
            'mouth_left': 61,
            'mouth_right': 291,
            'mouth_top': 13,
            'mouth_bottom': 14,
            'mouth_center_top': 0,
            'mouth_center_bottom': 17,
            
            # Jaw
            'jaw': 152
        }
        
        logger.info("EmotionDetector initialized successfully")
    
    def detect_emotion(self, face_data: Dict) -> Dict:
        """
        Detect emotion from face landmarks or cropped face
        
        Args:
            face_data: Dictionary containing face information from face detection module
                      Expected keys: 'landmarks', 'bbox', 'confidence'
        
        Returns:
            Dictionary with emotion detection results
        """
        try:
            if not face_data or 'landmarks' not in face_data:
                return self._get_default_emotion_result()
            
            landmarks = face_data['landmarks']
            if not landmarks or len(landmarks) < 468:
                return self._get_default_emotion_result()
            
            # Extract facial features
            features = self._extract_facial_features(landmarks)
            
            # Calculate emotion probabilities
            emotion_scores = self._calculate_emotion_scores(features)
            
            # Get dominant emotion
            dominant_emotion, confidence = self._get_dominant_emotion(emotion_scores)
            
            # Prepare result
            result = {
                'emotion': dominant_emotion,
                'confidence': confidence,
                'scores': emotion_scores,
                'features': features,
                'bbox': face_data.get('bbox', (0, 0, 0, 0)),
                'face_confidence': face_data.get('confidence', 0.0)
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error in emotion detection: {e}")
            return self._get_default_emotion_result()
    
    def _extract_facial_features(self, landmarks: List) -> Dict:
        """
        Extract key facial features from landmarks for emotion analysis
        
        Args:
            landmarks: List of facial landmarks
            
        Returns:
            Dictionary of extracted facial features
        """
        features = {}
        
        try:
            # Eye features
            features['left_eye_openness'] = self._calculate_eye_openness(
                landmarks[self.LANDMARK_INDICES['left_eye_top']],
                landmarks[self.LANDMARK_INDICES['left_eye_bottom']],
                landmarks[self.LANDMARK_INDICES['left_eye_outer']],
                landmarks[self.LANDMARK_INDICES['left_eye_inner']]
            )
            
            features['right_eye_openness'] = self._calculate_eye_openness(
                landmarks[self.LANDMARK_INDICES['right_eye_top']],
                landmarks[self.LANDMARK_INDICES['right_eye_bottom']],
                landmarks[self.LANDMARK_INDICES['right_eye_outer']],
                landmarks[self.LANDMARK_INDICES['right_eye_inner']]
            )
            
            # Eyebrow features
            features['left_eyebrow_raise'] = self._calculate_eyebrow_raise(
                landmarks[self.LANDMARK_INDICES['left_eyebrow_inner']],
                landmarks[self.LANDMARK_INDICES['left_eyebrow_outer']]
            )
            
            features['right_eyebrow_raise'] = self._calculate_eyebrow_raise(
                landmarks[self.LANDMARK_INDICES['right_eyebrow_inner']],
                landmarks[self.LANDMARK_INDICES['right_eyebrow_outer']]
            )
            
            # Mouth features
            features['mouth_openness'] = self._calculate_mouth_openness(
                landmarks[self.LANDMARK_INDICES['mouth_top']],
                landmarks[self.LANDMARK_INDICES['mouth_bottom']]
            )
            
            features['mouth_curve'] = self._calculate_mouth_curve(
                landmarks[self.LANDMARK_INDICES['mouth_left']],
                landmarks[self.LANDMARK_INDICES['mouth_right']],
                landmarks[self.LANDMARK_INDICES['mouth_center_top']]
            )
            
            # Jaw features
            features['jaw_openness'] = self._calculate_jaw_openness(
                landmarks[self.LANDMARK_INDICES['jaw']],
                landmarks[self.LANDMARK_INDICES['mouth_center_bottom']]
            )
            
        except Exception as e:
            logger.warning(f"Error extracting facial features: {e}")
            # Set default features
            features = {
                'left_eye_openness': 0.5,
                'right_eye_openness': 0.5,
                'left_eyebrow_raise': 0.0,
                'right_eyebrow_raise': 0.0,
                'mouth_openness': 0.1,
                'mouth_curve': 0.0,
                'jaw_openness': 0.1
            }
        
        return features
    
    def _calculate_eye_openness(self, top, bottom, outer, inner) -> float:
        """Calculate eye openness ratio"""
        try:
            vertical_dist = self._euclidean_distance(top, bottom)
            horizontal_dist = self._euclidean_distance(outer, inner)
            
            if horizontal_dist == 0:
                return 0.5
                
            openness = vertical_dist / horizontal_dist
            return min(max(openness, 0), 1)
        except:
            return 0.5
    
    def _calculate_eyebrow_raise(self, inner, outer) -> float:
        """Calculate eyebrow raise (vertical difference)"""
        try:
            raise_level = abs(inner[1] - outer[1])
            return min(max(raise_level, 0), 1)
        except:
            return 0.0
    
    def _calculate_mouth_openness(self, top, bottom) -> float:
        """Calculate mouth openness"""
        try:
            openness = self._euclidean_distance(top, bottom)
            return min(max(openness, 0), 1)
        except:
            return 0.1
    
    def _calculate_mouth_curve(self, left, right, center) -> float:
        """Calculate mouth curve (positive for smile, negative for frown)"""
        try:
            left_height = left[1] - center[1]
            right_height = right[1] - center[1]
            curve = (left_height + right_height) / 2
            return max(min(curve, 1), -1)
        except:
            return 0.0
    
    def _calculate_jaw_openness(self, jaw, mouth_bottom) -> float:
        """Calculate jaw openness"""
        try:
            openness = self._euclidean_distance(jaw, mouth_bottom)
            return min(max(openness, 0), 1)
        except:
            return 0.1
    
    def _euclidean_distance(self, point1, point2) -> float:
        """Calculate Euclidean distance between two points"""
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def _calculate_emotion_scores(self, features: Dict) -> Dict[str, float]:
        """
        Calculate emotion scores based on facial features using rule-based logic
        
        Args:
            features: Extracted facial features
            
        Returns:
            Dictionary of emotion scores
        """
        scores = {
            'happy': 0.0,
            'neutral': 0.0,
            'sad': 0.0,
            'angry': 0.0,
            'surprised': 0.0,
            'fearful': 0.0,
            'disgusted': 0.0
        }
        
        try:
            # Happy: Smiling mouth, relaxed eyes
            if features['mouth_curve'] > 0.1:
                scores['happy'] += 0.6
            if features['mouth_openness'] > 0.15:
                scores['happy'] += 0.2
            
            # Surprised: Wide eyes, open mouth, raised eyebrows
            if features['left_eye_openness'] > 0.7 and features['right_eye_openness'] > 0.7:
                scores['surprised'] += 0.4
            if features['mouth_openness'] > 0.3:
                scores['surprised'] += 0.3
            if features['left_eyebrow_raise'] > 0.2 and features['right_eyebrow_raise'] > 0.2:
                scores['surprised'] += 0.3
            
            # Sad: Downturned mouth, droopy eyes
            if features['mouth_curve'] < -0.1:
                scores['sad'] += 0.5
            if features['left_eye_openness'] < 0.4 and features['right_eye_openness'] < 0.4:
                scores['sad'] += 0.3
            
            # Angry: Furrowed brows, tense mouth
            if features['left_eyebrow_raise'] < -0.1 or features['right_eyebrow_raise'] < -0.1:
                scores['angry'] += 0.4
            if features['mouth_curve'] < -0.05 and features['mouth_openness'] < 0.1:
                scores['angry'] += 0.4
            
            # Fearful: Wide eyes, tense mouth, raised eyebrows
            if features['left_eye_openness'] > 0.6 and features['right_eye_openness'] > 0.6:
                scores['fearful'] += 0.3
            if features['mouth_openness'] < 0.2 and features['mouth_curve'] < 0:
                scores['fearful'] += 0.4
            
            # Disgusted: Wrinkled nose (simulated with mouth and brow movements)
            if features['mouth_curve'] < -0.05 and features['left_eyebrow_raise'] > 0.1:
                scores['disgusted'] += 0.5
            
            # Neutral: Default state
            neutral_score = 1.0
            for emotion in ['happy', 'surprised', 'sad', 'angry', 'fearful', 'disgusted']:
                neutral_score -= scores[emotion] * 0.15
            scores['neutral'] = max(0.0, neutral_score)
            
            # Normalize scores
            total = sum(scores.values())
            if total > 0:
                for emotion in scores:
                    scores[emotion] /= total
            
        except Exception as e:
            logger.warning(f"Error calculating emotion scores: {e}")
            scores['neutral'] = 1.0
        
        return scores
    
    def _get_dominant_emotion(self, emotion_scores: Dict) -> Tuple[str, float]:
        """
        Get the dominant emotion and its confidence
        
        Args:
            emotion_scores: Dictionary of emotion scores
            
        Returns:
            Tuple of (emotion, confidence)
        """
        try:
            dominant_emotion = max(emotion_scores.items(), key=lambda x: x[1])
            emotion, confidence = dominant_emotion
            
            if confidence < self.confidence_threshold:
                return 'neutral', confidence
            
            return emotion, confidence
        except:
            return 'neutral', 0.0
    
    def _get_default_emotion_result(self) -> Dict:
        """Return default emotion result when detection fails"""
        return {
            'emotion': 'neutral',
            'confidence': 0.0,
            'scores': {'neutral': 1.0},
            'features': {},
            'bbox': (0, 0, 0, 0),
            'face_confidence': 0.0
        }
    
    def draw_emotion_info(self, frame: np.ndarray, emotion_result: Dict) -> np.ndarray:
        """
        Draw emotion information on the frame
        
        Args:
            frame: Input frame
            emotion_result: Emotion detection result
            
        Returns:
            Frame with emotion visualization
        """
        if not self.enable_visualization:
            return frame
        
        output_frame = frame.copy()
        emotion = emotion_result['emotion']
        confidence = emotion_result['confidence']
        bbox = emotion_result['bbox']
        
        if bbox == (0, 0, 0, 0):
            return output_frame
        
        x, y, w, h = bbox
        color = self.EMOTION_COLORS.get(emotion, (255, 255, 255))
        
        # Draw emotion label above bounding box
        label = f"{emotion}: {confidence:.2f}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        
        # Background for text
        cv2.rectangle(output_frame, 
                     (x, y - label_size[1] - 10), 
                     (x + label_size[0], y), 
                     color, -1)
        
        # Emotion text
        cv2.putText(output_frame, label, 
                   (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        # Emotion indicator dot
        cv2.circle(output_frame, (x + w - 10, y + 10), 8, color, -1)
        
        return output_frame





def main():
    """
    Main function to test emotion detection standalone
    """
    logger.info("Emotion Detection Module - Standalone Mode")
    
    # Initialize emotion detector
    emotion_detector = EmotionDetector()
    
    # Create sample face data for testing
    sample_landmarks = [(0.5, 0.5, 0.0) for _ in range(468)]
    sample_face_data = {
        'landmarks': sample_landmarks,
        'bbox': (100, 100, 200, 200),
        'confidence': 0.95
    }
    
    # Test emotion detection
    emotion_result = emotion_detector.detect_emotion(sample_face_data)
    
    print("\n=== Emotion Detection Test ===")
    print(f"Detected Emotion: {emotion_result['emotion']}")
    print(f"Confidence: {emotion_result['confidence']:.2f}")
    print("==============================")
    
    # Create test frame
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    output_frame = emotion_detector.draw_emotion_info(test_frame, emotion_result)
    
    cv2.putText(output_frame, "Emotion Detection - Test Mode", 
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(output_frame, "Press 'q' to quit", 
               (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    cv2.imshow('Emotion Detection - Standalone Test', output_frame)
    
    try:
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        logger.info("Emotion detection test completed")


if __name__ == "__main__":
    main()