@echo off
REM Development startup script for OCR microservice

echo Starting OCR Microservice in development mode...

REM Set environment variables for development
set DEBUG=true
set LOG_LEVEL=DEBUG
set OCR_USE_GPU=false
set HOST=127.0.0.1
set PORT=8000

REM Install dependencies if needed
echo Installing dependencies...
uv sync

REM Start the service
echo Starting FastAPI server...
uv run python -m uvicorn src.app:app --host %HOST% --port %PORT% --reload --log-level debug

pause
