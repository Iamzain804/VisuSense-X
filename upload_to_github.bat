@echo off
echo Uploading VisuSense-X to GitHub...

REM Initialize git repository
git init

REM Add all files
git add .

REM First commit
git commit -m "Initial commit: VisuSense-X Computer Vision Detection System"

REM Add remote repository (replace YOUR_USERNAME with your GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/VisuSense-X.git

REM Push to GitHub
git branch -M main
git push -u origin main

echo Upload complete!
pause