"""
Pydantic models for OCR microservice data structures.
Defines schemas for API requests, responses, and internal data representation.
"""
from typing import List, Optional, Dict, Any, Union
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field, ConfigDict


class ProcessingStatus(str, Enum):
    """Task processing status."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class OCRMode(str, Enum):
    """OCR processing modes."""
    TEXT_ONLY = "text_only"
    TEXT_WITH_LAYOUT = "text_with_layout"
    TABLES = "tables"
    FULL_ANALYSIS = "full_analysis"


class BoundingBox(BaseModel):
    """Bounding box coordinates."""
    x1: int = Field(..., description="Left coordinate")
    y1: int = Field(..., description="Top coordinate")
    x2: int = Field(..., description="Right coordinate")
    y2: int = Field(..., description="Bottom coordinate")
    
    @property
    def width(self) -> int:
        return self.x2 - self.x1
    
    @property
    def height(self) -> int:
        return self.y2 - self.y1
    
    @property
    def area(self) -> int:
        return self.width * self.height


class TextBlock(BaseModel):
    """Text block with bounding box and metadata."""
    text: str = Field(..., description="Extracted text content")
    bbox: BoundingBox = Field(..., description="Bounding box coordinates")
    confidence: float = Field(..., ge=0.0, le=1.0, description="OCR confidence score")
    block_type: str = Field(default="text", description="Block type (text, heading, etc.)")
    language: Optional[str] = Field(None, description="Detected language")
    font_size: Optional[float] = Field(None, description="Estimated font size")


class TableCell(BaseModel):
    """Individual table cell."""
    text: str = Field(..., description="Cell text content")
    bbox: BoundingBox = Field(..., description="Cell bounding box")
    row: int = Field(..., ge=0, description="Row index")
    col: int = Field(..., ge=0, description="Column index")
    rowspan: int = Field(default=1, ge=1, description="Number of rows spanned")
    colspan: int = Field(default=1, ge=1, description="Number of columns spanned")
    confidence: float = Field(..., ge=0.0, le=1.0, description="OCR confidence")


class TableRow(BaseModel):
    """Table row containing cells."""
    cells: List[TableCell] = Field(..., description="Cells in this row")
    row_index: int = Field(..., ge=0, description="Row index in table")


class TableStructure(BaseModel):
    """Complete table structure with rows and metadata."""
    bbox: BoundingBox = Field(..., description="Table bounding box")
    rows: List[TableRow] = Field(..., description="Table rows")
    html_representation: Optional[str] = Field(None, description="HTML table representation")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Table detection confidence")
    num_rows: Optional[int] = Field(None, description="Number of rows")
    num_cols: Optional[int] = Field(None, description="Number of columns")


class LayoutElement(BaseModel):
    """Document layout element (heading, paragraph, etc.)."""
    element_type: str = Field(..., description="Element type (title, heading, paragraph, list_item)")
    bbox: BoundingBox = Field(..., description="Element bounding box")
    text: str = Field(..., description="Element text content")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    level: Optional[int] = Field(None, description="Hierarchy level (for headings)")


class OCRResult(BaseModel):
    """Complete OCR processing result."""
    text_blocks: List[TextBlock] = Field(..., description="All detected text blocks")
    tables: List[TableStructure] = Field(default_factory=list, description="Detected tables")
    layout_elements: List[LayoutElement] = Field(default_factory=list, description="Layout analysis results")
    full_text: str = Field(..., description="Complete extracted text")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Overall confidence score")
    language: str = Field(..., description="Detected/processed language")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


# API Request/Response Models

class OCRProcessingOptions(BaseModel):
    """Options for OCR processing."""
    mode: OCRMode = Field(default=OCRMode.FULL_ANALYSIS, description="Processing mode")
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Minimum confidence threshold")
    language: Optional[str] = Field(None, description="Target language (auto-detect if None)")
    detect_tables: bool = Field(default=True, description="Enable table detection")
    detect_layout: bool = Field(default=True, description="Enable layout analysis")
    deskew: bool = Field(default=True, description="Apply deskewing correction")
    enhance_image: bool = Field(default=False, description="Apply image enhancement preprocessing")


class OCRProcessingRequest(BaseModel):
    """Request to process a document."""
    options: OCRProcessingOptions = Field(default_factory=OCRProcessingOptions)
    callback_url: Optional[str] = Field(None, description="Callback URL for async processing")
    priority: int = Field(default=0, description="Processing priority (higher = more priority)")


class TaskInfo(BaseModel):
    """Information about a processing task."""
    model_config = ConfigDict(
        json_encoders={
            datetime: lambda v: v.isoformat() if v else None
        }
    )
    
    task_id: str = Field(..., description="Unique task identifier")
    status: ProcessingStatus = Field(..., description="Current task status")
    created_at: datetime = Field(..., description="Task creation timestamp")
    started_at: Optional[datetime] = Field(None, description="Processing start timestamp")
    completed_at: Optional[datetime] = Field(None, description="Processing completion timestamp")
    progress: float = Field(default=0.0, ge=0.0, le=100.0, description="Progress percentage")
    error_message: Optional[str] = Field(None, description="Error message if failed")
    result_url: Optional[str] = Field(None, description="URL to download results")


class OCRProcessingResponse(BaseModel):
    """Response from OCR processing request."""
    task_id: str = Field(..., description="Task identifier for tracking")
    status: ProcessingStatus = Field(..., description="Initial task status")
    message: str = Field(..., description="Response message")
    estimated_completion_time: Optional[int] = Field(None, description="Estimated completion time in seconds")


class OCRResultResponse(BaseModel):
    """Response containing OCR results."""
    task_id: str = Field(..., description="Task identifier")
    status: ProcessingStatus = Field(..., description="Task status")
    result: Optional[OCRResult] = Field(None, description="OCR processing result")
    error_message: Optional[str] = Field(None, description="Error message if failed")
    processing_stats: Dict[str, Any] = Field(default_factory=dict, description="Processing statistics")


class HealthCheckResponse(BaseModel):
    """Health check response."""
    model_config = ConfigDict(
        json_encoders={
            datetime: lambda v: v.isoformat() if v else None
        }
    )
    
    status: str = Field(..., description="Service status")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Check timestamp")
    version: str = Field(default="0.1.0", description="Service version")
    ocr_available: bool = Field(..., description="OCR engine availability")
    table_detection: bool = Field(..., description="Table detection capability")
    language: str = Field(..., description="Default language")
    uptime_seconds: Optional[float] = Field(None, description="Service uptime")


class ServiceStats(BaseModel):
    """Service statistics."""
    total_requests: int = Field(default=0, description="Total requests processed")
    successful_requests: int = Field(default=0, description="Successful requests")
    failed_requests: int = Field(default=0, description="Failed requests")
    average_processing_time: float = Field(default=0.0, description="Average processing time (ms)")
    active_tasks: int = Field(default=0, description="Currently active tasks")
    queue_length: int = Field(default=0, description="Tasks waiting in queue")


# Error Response Models

class ErrorDetail(BaseModel):
    """Error detail information."""
    type: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional error details")


class ErrorResponse(BaseModel):
    """Standard error response."""
    model_config = ConfigDict(
        json_encoders={
            datetime: lambda v: v.isoformat() if v else None
        }
    )
    
    error: ErrorDetail = Field(..., description="Error information")
    task_id: Optional[str] = Field(None, description="Associated task ID")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Error timestamp")
    request_id: Optional[str] = Field(None, description="Request identifier for tracking")


# Configuration Models

class OCRConfig(BaseModel):
    """OCR service configuration."""
    model_config = ConfigDict(str_strip_whitespace=True)
    
    # PaddleOCR settings
    use_gpu: bool = Field(default=False, description="Use GPU acceleration")
    use_angle_cls: bool = Field(default=True, description="Use angle classification")
    default_language: str = Field(default="en", description="Default OCR language")
    
    # Processing settings
    max_image_size: int = Field(default=4096, description="Maximum image dimension")
    default_confidence_threshold: float = Field(default=0.5, description="Default confidence threshold")
    
    # Performance settings
    max_concurrent_tasks: int = Field(default=4, description="Maximum concurrent processing tasks")
    task_timeout_seconds: int = Field(default=300, description="Task timeout in seconds")
    
    # Storage settings
    upload_dir: str = Field(default="uploads", description="Upload directory")
    results_dir: str = Field(default="results", description="Results storage directory")
    max_file_size_mb: int = Field(default=50, description="Maximum file size in MB")
    
    # Cache settings
    enable_result_cache: bool = Field(default=True, description="Enable result caching")
    cache_ttl_hours: int = Field(default=24, description="Cache TTL in hours")


class RedisConfig(BaseModel):
    """Redis configuration for task queue and caching."""
    host: str = Field(default="localhost", description="Redis host")
    port: int = Field(default=6379, description="Redis port")
    db: int = Field(default=0, description="Redis database number")
    password: Optional[str] = Field(None, description="Redis password")
    max_connections: int = Field(default=10, description="Maximum connection pool size")


class AppConfig(BaseModel):
    """Complete application configuration."""
    # Service settings
    service_name: str = Field(default="ocr-microservice", description="Service name")
    version: str = Field(default="0.1.0", description="Service version")
    debug: bool = Field(default=False, description="Debug mode")
    
    # Server settings
    host: str = Field(default="0.0.0.0", description="Server host")
    port: int = Field(default=8000, description="Server port")
    workers: int = Field(default=1, description="Number of workers")
    
    # OCR and Redis configs
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    
    # Logging
    log_level: str = Field(default="INFO", description="Log level")
    log_file: Optional[str] = Field(None, description="Log file path")