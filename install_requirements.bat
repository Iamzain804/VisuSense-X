@echo off
echo Installing VisuSenseX Requirements...
echo.

echo Upgrading pip first...
python -m pip install --upgrade pip
echo.

echo Installing core dependencies...
pip install opencv-python>=4.5.0
pip install numpy>=1.21.0
pip install typing-extensions>=4.0.0
echo.

echo Installing MediaPipe (trying multiple versions)...
pip install mediapipe>=0.8.9 || (
    echo Trying alternative MediaPipe version...
    pip install mediapipe==0.9.3.0 || (
        echo Trying older MediaPipe version...
        pip install mediapipe==0.8.11
    )
)

echo.
echo Installation completed!
echo.
echo If MediaPipe installation failed, try:
echo pip install --upgrade pip setuptools wheel
echo pip install mediapipe --no-cache-dir
echo.
echo To run the modules:
echo python Face_detection.py
echo python Emotion_detection.py
echo python Hand_body_detection.py
echo.
pause