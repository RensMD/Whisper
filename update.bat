@echo off
echo Updating Whisper...
cd /d "%~dp0"
git pull
pip install -r requirements.txt --quiet
echo Done. Restart Whisper to apply changes.
pause
