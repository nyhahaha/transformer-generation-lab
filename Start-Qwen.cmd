@echo off
setlocal
cd /d "%~dp0"
echo Starting Qwen lab. Keep this window open while using the page.
echo Startup details will be saved to qwen-server.log in this folder.
echo The server will test port 8765, a fresh port, and IPv6 if needed.
echo Use the NEW page opened after SELF-CHECK OK, not the old port 8000 tab.
where py >nul 2>&1
if not errorlevel 1 (
    py -3 -u serve.py --open
) else (
    python -u serve.py --open
)
if errorlevel 1 (
    echo Startup failed. Please copy the error above.
    pause
)
