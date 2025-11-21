@echo off
echo MediaPipe Installation Fix Script
echo ================================
echo.

echo Step 1: Upgrading pip, setuptools, and wheel...
python -m pip install --upgrade pip setuptools wheel
echo.

echo Step 2: Clearing pip cache...
pip cache purge
echo.

echo Step 3: Installing MediaPipe (Method 1)...
pip install mediapipe --no-cache-dir
if %errorlevel% equ 0 (
    echo MediaPipe installed successfully!
    goto :success
)

echo.
echo Method 1 failed. Trying Method 2...
pip install mediapipe==0.9.3.0 --no-cache-dir
if %errorlevel% equ 0 (
    echo MediaPipe 0.9.3.0 installed successfully!
    goto :success
)

echo.
echo Method 2 failed. Trying Method 3...
pip install mediapipe==0.8.11 --no-cache-dir
if %errorlevel% equ 0 (
    echo MediaPipe 0.8.11 installed successfully!
    goto :success
)

echo.
echo All methods failed. Manual installation required.
echo Please try:
echo 1. Check your Python version: python --version
echo 2. Check your system architecture: python -c "import platform; print(platform.architecture())"
echo 3. Visit: https://pypi.org/project/mediapipe/#files
echo 4. Download compatible .whl file manually
echo.
goto :end

:success
echo.
echo Testing MediaPipe installation...
python -c "import mediapipe as mp; print('MediaPipe version:', mp.__version__); print('Installation successful!')"
echo.

:end
pause