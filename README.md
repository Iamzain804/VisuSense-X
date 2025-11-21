# VisuSenseX - Computer Vision Detection System

Real-time detection system with three standalone modules for face detection, emotion recognition, and hand/body detection.

## 📁 Project Structure
```
VisuSenseX/
├── Face_detection.py          # Face detection using MediaPipe
├── Emotion_detection.py       # Emotion recognition from facial landmarks
├── Hand_body_detection.py     # Hand and body pose detection
├── requirements.txt           # Python dependencies
├── install_requirements.bat   # Windows installation script
└── README.md                 # This file
```

## 🚀 Quick Start

### 1. Install Dependencies
**Windows:**
```bash
# Run the batch file
install_requirements.bat

# Or manually install
pip install -r requirements.txt
```

**Linux/Mac:**
```bash
pip install -r requirements.txt
```

### 2. Run Individual Modules
```bash
# Face Detection
python Face_detection.py

# Emotion Detection (Test Mode)
python Emotion_detection.py

# Hand & Body Detection
python Hand_body_detection.py
```

## 📋 Requirements

### Core Dependencies:
- **opencv-python** (4.8.1.78) - Computer vision and camera handling
- **mediapipe** (0.10.7) - Face, hand, and pose detection
- **numpy** (1.24.3) - Numerical computations
- **typing-extensions** (4.7.1) - Type hints support

### System Requirements:
- Python 3.7+
- Webcam/Camera (for real-time detection)
- Windows/Linux/Mac OS

## 🎯 Module Features

### Face_detection.py
- Real-time face detection using MediaPipe
- Facial landmarks extraction (468 points)
- Confidence-based filtering
- Performance monitoring (FPS)
- Multiple visualization options

### Emotion_detection.py
- 7 emotion categories: Happy, Sad, Angry, Surprised, Fearful, Disgusted, Neutral
- Rule-based emotion analysis from facial landmarks
- Standalone test mode with sample data
- Confidence thresholding

### Hand_body_detection.py
- Hand detection and tracking (up to 2 hands)
- Body pose estimation (33 landmarks)
- Left/Right hand classification
- Real-time skeleton visualization

## 🎮 Controls

### Common Controls:
- `q` - Quit application
- `h` - Show help menu

### Face Detection:
- Real-time camera feed with face bounding boxes
- Confidence scores and face IDs

### Hand & Body Detection:
- Hand landmarks and connections
- Body pose skeleton
- Bounding boxes for detected hands/pose

## 🔧 Configuration

Each module can be configured by modifying parameters in the class constructors:

```python
# Face Detection
face_detector = FaceDetector(
    model_selection=0,              # 0=short-range, 1=long-range
    min_detection_confidence=0.5,   # Detection threshold
    enable_landmarks=True           # Enable facial landmarks
)

# Emotion Detection
emotion_detector = EmotionDetector(
    confidence_threshold=0.6,       # Emotion confidence threshold
    enable_visualization=True       # Enable emotion visualization
)

# Hand & Body Detection
hand_body_detector = HandBodyDetector(
    enable_hands=True,              # Enable hand detection
    enable_pose=True,               # Enable pose detection
    min_detection_confidence=0.5    # Detection threshold
)
```

## 🐛 Troubleshooting

### Common Issues:

1. **Camera not opening:**
   - Check if camera is being used by another application
   - Try changing camera ID in code (0, 1, 2, etc.)

2. **MediaPipe installation issues:**
   ```bash
   pip install --upgrade pip
   pip install mediapipe==0.10.7
   ```

3. **OpenCV issues:**
   ```bash
   pip uninstall opencv-python
   pip install opencv-python==4.8.1.78
   ```

4. **Performance issues:**
   - Lower camera resolution in code
   - Reduce detection confidence thresholds
   - Close other applications using camera/CPU

## 📊 Performance

- **Face Detection:** ~30 FPS on modern hardware
- **Emotion Detection:** Lightweight rule-based processing
- **Hand & Body Detection:** ~25-30 FPS depending on complexity

## 🔄 Module Independence

Each module is completely standalone:
- No cross-module dependencies
- Can be run independently
- Easy to integrate into other projects
- Modular architecture for easy maintenance

## 📝 License

This project is part of the VisuSenseX detection system.

## 👥 Authors

VisuSenseX Team - 2024