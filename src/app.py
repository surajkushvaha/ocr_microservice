"""
Main FastAPI application for OCR microservice.
Provides REST API endpoints for document OCR processing.
"""
import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
import uvicorn

from .config import config
from .models import (
    HealthCheckResponse, ServiceStats, ErrorResponse,
    ProcessingStatus
)
from .ocr_service import OCRService
from .routers import ocr_router
from .logging_config import setup_logging
from .task_manager import initialize_task_manager


# Global service instances
ocr_service: OCRService = None
task_manager = None
service_stats = ServiceStats()
startup_time = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    # Startup
    global ocr_service, task_manager
    
    logger = logging.getLogger(__name__)
    logger.info(f"Starting {config.service_name} v{config.version}")
    
    try:
        # Initialize OCR service
        ocr_service = OCRService(
            use_angle_cls=config.ocr.use_angle_cls,
            use_gpu=config.ocr.use_gpu,  # Use GPU configuration from settings
            lang=config.ocr.default_language,
        )
        
        logger.info("OCR service initialized successfully")
        
        # Initialize task manager
        task_manager = initialize_task_manager(ocr_service)
        logger.info("Task manager initialized successfully")
        
        # Test OCR service
        health = await ocr_service.health_check()
        if health["status"] != "healthy":
            raise RuntimeError(f"OCR service health check failed: {health}")
        
        logger.info("OCR service health check passed")
        
    except Exception as e:
        logger.error(f"Failed to initialize OCR service: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down OCR microservice")
    if task_manager:
        await task_manager.shutdown()


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    
    # Setup logging
    setup_logging(config.log_level, config.log_file)
    
    # Create FastAPI app
    app = FastAPI(
        title="OCR Microservice",
        description="Document OCR processing with PaddleOCR - text extraction, tables, and layout analysis",
        version=config.version,
        lifespan=lifespan,
        docs_url="/docs" if config.debug else None,
        redoc_url="/redoc" if config.debug else None,
    )
    
    # Add middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["*"]  # Configure appropriately for production
    )
    
    # Add routers
    app.include_router(ocr_router, prefix="/api/v1")
    
    # Root health check
    @app.get("/", response_model=Dict[str, str])
    async def root():
        """Root endpoint - basic service info."""
        return {
            "service": config.service_name,
            "version": config.version,
            "status": "running",
            "docs": "/docs" if config.debug else "disabled"
        }
    
    # Detailed health check
    @app.get("/health", response_model=HealthCheckResponse)
    async def health_check():
        """Comprehensive health check endpoint."""
        try:
            # Check OCR service
            ocr_health = await get_ocr_service().health_check()
            
            uptime = time.time() - startup_time
            
            return HealthCheckResponse(
                status=ocr_health["status"],
                version=config.version,
                ocr_available=ocr_health["ocr_available"],
                table_detection=ocr_health["table_detection"],
                language=ocr_health["language"],
                uptime_seconds=uptime
            )
            
        except Exception as e:
            logging.getLogger(__name__).error(f"Health check failed: {e}")
            raise HTTPException(
                status_code=503,
                detail=ErrorResponse(
                    error={
                        "type": "HealthCheckFailed",
                        "message": str(e)
                    }
                ).dict()
            )
    
    # Service statistics
    @app.get("/stats", response_model=ServiceStats)
    async def get_stats():
        """Get service statistics."""
        return service_stats
    
    # Readiness probe for Kubernetes
    @app.get("/ready")
    async def readiness():
        """Kubernetes readiness probe."""
        try:
            health = await get_ocr_service().health_check()
            if health["status"] == "healthy":
                return {"status": "ready"}
            else:
                raise HTTPException(status_code=503, detail="Not ready")
        except Exception:
            raise HTTPException(status_code=503, detail="Not ready")
    
    # Liveness probe for Kubernetes
    @app.get("/alive")
    async def liveness():
        """Kubernetes liveness probe."""
        return {"status": "alive"}
    
    return app


def get_ocr_service() -> OCRService:
    """Get OCR service instance (dependency injection)."""
    global ocr_service
    if ocr_service is None:
        raise HTTPException(
            status_code=503,
            detail="OCR service not initialized"
        )
    return ocr_service


def get_service_stats() -> ServiceStats:
    """Get service statistics instance."""
    return service_stats


def increment_request_counter(success: bool = True):
    """Increment request counters."""
    service_stats.total_requests += 1
    if success:
        service_stats.successful_requests += 1
    else:
        service_stats.failed_requests += 1


# Create app instance
app = create_app()


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=config.host,
        port=config.port,
        workers=1,  # Use 1 worker for development
        log_level=config.log_level.lower(),
        reload=config.debug,
    )