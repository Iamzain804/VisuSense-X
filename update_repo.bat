@echo off
echo Updating VisuSense-X repository...

REM Add all new/modified files
git add .

REM Commit changes with message
git commit -m "Updated files"

REM Push to GitHub
git push

echo Update complete!
pause