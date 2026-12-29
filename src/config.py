"""
Configuration management for OCR microservice.
Handles environment variables, settings validation, and configuration loading.
"""
import os
from typing import Optional
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from .models import AppConfig, OCRConfig, RedisConfig


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )
    
    # Service Configuration
    SERVICE_NAME: str = "ocr-microservice"
    VERSION: str = "0.1.0"
    DEBUG: bool = False
    
    # Server Configuration
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    WORKERS: int = 1
    
    # Access control. Without API_KEY only requests from this machine are served.
    API_KEY: Optional[str] = None
    CORS_ORIGINS: str = ""  # Comma-separated list of allowed web origins
    
    # OCR Configuration
    OCR_USE_GPU: bool = False
    OCR_USE_ANGLE_CLS: bool = True
    OCR_DEFAULT_LANGUAGE: str = "en"
    OCR_MAX_IMAGE_SIZE: int = 4096
    OCR_DEFAULT_CONFIDENCE_THRESHOLD: float = 0.5
    OCR_MAX_CONCURRENT_TASKS: int = 4
    OCR_TASK_TIMEOUT_SECONDS: int = 300
    
    # Storage Configuration
    UPLOAD_DIR: str = "uploads"
    RESULTS_DIR: str = "results"
    MAX_FILE_SIZE_MB: int = 50
    
    # Cache Configuration
    ENABLE_RESULT_CACHE: bool = True
    CACHE_TTL_HOURS: int = 24
    
    # Redis Configuration
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_PASSWORD: Optional[str] = None
    REDIS_MAX_CONNECTIONS: int = 10
    
    # Logging Configuration
    LOG_LEVEL: str = "INFO"
    LOG_FILE: Optional[str] = None
    
    # Model Paths (optional custom model directories)
    OCR_DET_MODEL_DIR: Optional[str] = None
    OCR_REC_MODEL_DIR: Optional[str] = None
    OCR_CLS_MODEL_DIR: Optional[str] = None
    OCR_TABLE_MODEL_DIR: Optional[str] = None
    
    def to_app_config(self) -> AppConfig:
        """Convert to structured AppConfig object."""
        return AppConfig(
            service_name=self.SERVICE_NAME,
            version=self.VERSION,
            debug=self.DEBUG,
            host=self.HOST,
            port=self.PORT,
            workers=self.WORKERS,
            api_key=self.API_KEY or None,
            cors_origins=[o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()],
            ocr=OCRConfig(
                use_gpu=self.OCR_USE_GPU,
                use_angle_cls=self.OCR_USE_ANGLE_CLS,
                default_language=self.OCR_DEFAULT_LANGUAGE,
                max_image_size=self.OCR_MAX_IMAGE_SIZE,
                default_confidence_threshold=self.OCR_DEFAULT_CONFIDENCE_THRESHOLD,
                max_concurrent_tasks=self.OCR_MAX_CONCURRENT_TASKS,
                task_timeout_seconds=self.OCR_TASK_TIMEOUT_SECONDS,
                upload_dir=self.UPLOAD_DIR,
                results_dir=self.RESULTS_DIR,
                max_file_size_mb=self.MAX_FILE_SIZE_MB,
                enable_result_cache=self.ENABLE_RESULT_CACHE,
                cache_ttl_hours=self.CACHE_TTL_HOURS,
            ),
            redis=RedisConfig(
                host=self.REDIS_HOST,
                port=self.REDIS_PORT,
                db=self.REDIS_DB,
                password=self.REDIS_PASSWORD,
                max_connections=self.REDIS_MAX_CONNECTIONS,
            ),
            log_level=self.LOG_LEVEL,
            log_file=self.LOG_FILE,
        )


def load_config() -> AppConfig:
    """Load and validate application configuration."""
    settings = Settings()
    config = settings.to_app_config()
    
    # Create required directories
    Path(config.ocr.upload_dir).mkdir(parents=True, exist_ok=True)
    Path(config.ocr.results_dir).mkdir(parents=True, exist_ok=True)
    
    return config


def get_model_paths(settings: Settings) -> dict:
    """Get custom model paths if specified."""
    return {
        'det_model_dir': settings.OCR_DET_MODEL_DIR,
        'rec_model_dir': settings.OCR_REC_MODEL_DIR,
        'cls_model_dir': settings.OCR_CLS_MODEL_DIR,
        'table_model_dir': settings.OCR_TABLE_MODEL_DIR,
    }


# Global configuration instance
config = load_config()