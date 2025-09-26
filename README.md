# OCR Microservice

A high-performance OCR (Optical Character Recognition) microservice built with FastAPI and PaddleOCR for document processing, text extraction, and table detection.

##  Features

- **Text Extraction**: Extract text from images and documents using PaddleOCR
- **Table Detection**: Detect and extract structured data from tables
- **Multi-language Support**: Support for multiple languages including English, Chinese, and more
- **Document Processing**: Handle various image formats (PNG, JPG, PDF, etc.)
- **Background Processing**: Async task processing with Celery and Redis
- **REST API**: RESTful API endpoints with automatic documentation
- **Health Monitoring**: Built-in health checks and service statistics
- **Development Tools**: Hot reload, debug logging, and comprehensive error handling

##  Prerequisites

- **Python 3.13+** - Required for running the application
- **uv** - Modern Python package manager (will be installed automatically)

##  Installation & Setup

### Step 1: Clone the Repository
`ash
git clone <repository-url>
cd ocr_microservice
`

### Step 2: Install uv Package Manager
The project uses uv for dependency management. If not already installed:

**Windows (PowerShell):**
`powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
`

**macOS/Linux:**
`ash
curl -LsSf https://astral.sh/uv/install.sh | sh
`

### Step 3: Install Dependencies
`ash
uv sync
`
This will create a virtual environment and install all required dependencies including:
- FastAPI & Uvicorn for the web framework
- PaddleOCR & PaddlePaddle for OCR processing
- Celery & Redis for background tasks
- Pydantic for data validation
- And many more...

##  Running the Application

### Option 1: Using Development Script (Recommended)
`ash
# Windows
.\dev.bat

# Or manually set environment and run
="true"
="DEBUG" 
="false"
uv run python -m uvicorn src.app:app --host 127.0.0.1 --port 8000 --reload
`

### Option 2: Manual Start
`ash
# Install dependencies
uv sync

# Start the service
uv run python -m uvicorn src.app:app --host 127.0.0.1 --port 8000 --reload --log-level debug
`

##  API Endpoints

Once running, the service will be available at: **http://127.0.0.1:8000**

### Core Endpoints:
- GET / - Service information
- GET /health - Comprehensive health check
- GET /stats - Service statistics
- GET /docs - Swagger API documentation
- GET /redoc - ReDoc API documentation

### OCR Endpoints:
- POST /api/v1/ocr/extract - Extract text from images
- POST /api/v1/ocr/tables - Detect and extract tables
- GET /api/v1/ocr/status/{task_id} - Check processing status

##  Configuration

### Environment Variables:
`ash
DEBUG=true                    # Enable debug mode
LOG_LEVEL=DEBUG              # Logging level
OCR_USE_GPU=false            # Use GPU for OCR processing
OCR_USE_ANGLE_CLS=true       # Use angle classification
OCR_DEFAULT_LANGUAGE=en      # Default OCR language
HOST=127.0.0.1              # Server host
PORT=8000                    # Server port
REDIS_URL=redis://localhost:6379/0  # Redis connection
`

### Configuration Files:
- pyproject.toml - Project dependencies and metadata
- src/config.py - Application configuration management
- .env - Environment variables (create from .env.example)

##  Project Structure

`
ocr_microservice/
 src/
    __init__.py
    app.py              # FastAPI application
    config.py           # Configuration management
    models.py           # Pydantic models
    ocr_service.py      # OCR processing logic
    task_manager.py     # Background task management
    logging_config.py   # Logging configuration
    routers/
        __init__.py
        ocr.py          # OCR API routes
 tests/
    test_basic.py       # Basic tests
 dev.bat                 # Development startup script
 pyproject.toml          # Project configuration
 uv.lock                 # Dependency lock file
 README.md               # This file
`

##  Testing

Run the test suite:
`ash
uv run pytest
`

Run specific tests:
`ash
uv run pytest test_basic.py -v
`

##  Troubleshooting

### Common Issues:

1. **uv not found**: Make sure uv is installed and in your PATH
2. **GPU issues**: Set OCR_USE_GPU=false for CPU-only processing
3. **Redis connection**: Ensure Redis is running for background tasks
4. **Import errors**: Run uv sync to install all dependencies

### Getting Help:
- Check the API documentation at /docs
- Review logs for detailed error messages
- Open an issue on GitHub for bugs or feature requests

---

**Note**: main.nobody file should be ignored - use dev.bat or manual uv commands instead.
