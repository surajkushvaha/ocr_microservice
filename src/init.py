"""
Initialization module for OCR microservice.
"""
import asyncio
import logging

from .app import create_app
from .config import config
from .logging_config import setup_logging
from .ocr_service import OCRService
from .task_manager import initialize_task_manager


def init_ocr_microservice():
    """Initialize OCR microservice components."""
    print("Initializing OCR Microservice...")
    
    # Setup logging
    setup_logging(config.log_level, config.log_file)
    logger = logging.getLogger(__name__)
    
    logger.info(f"Starting {config.service_name} v{config.version}")
    logger.info(f"Configuration: Debug={config.debug}, GPU={config.ocr.use_gpu}")
    
    try:
        # Initialize OCR service
        ocr_service = OCRService(
            use_angle_cls=config.ocr.use_angle_cls,
            use_gpu=config.ocr.use_gpu,
            lang=config.ocr.default_language,
        )
        
        # Initialize task manager
        task_manager = initialize_task_manager(ocr_service)
        
        logger.info("OCR microservice initialized successfully")
        return True
        
    except Exception as e:
        logger.error(f"Failed to initialize OCR microservice: {e}")
        return False


async def health_check():
    """Run a basic health check."""
    try:
        from .app import get_ocr_service
        ocr_service = get_ocr_service()
        health = await ocr_service.health_check()
        return health["status"] == "healthy"
    except Exception as e:
        logging.getLogger(__name__).error(f"Health check failed: {e}")
        return False