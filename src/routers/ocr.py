"""
OCR API endpoints for document processing.
Handles file upload, processing requests, and result retrieval.
"""
import asyncio
import uuid
from typing import List, Optional
from pathlib import Path
import aiofiles

from fastapi import APIRouter, HTTPException, UploadFile, File, Depends, BackgroundTasks
from fastapi.responses import JSONResponse

from ..models import (
    OCRProcessingRequest, OCRProcessingResponse, OCRResultResponse,
    TaskInfo, ProcessingStatus, ErrorResponse, OCRMode, OCRProcessingOptions
)
from ..config import config
from ..ocr_service import OCRService
from ..task_manager import TaskManager, get_task_manager


router = APIRouter(prefix="/ocr", tags=["OCR Processing"])

# In-memory task storage (replace with Redis in production)
tasks_db = {}


@router.post("/process", response_model=OCRProcessingResponse)
async def process_document(
    file: UploadFile = File(..., description="Document file to process"),
    mode: OCRMode = OCRMode.FULL_ANALYSIS,
    confidence_threshold: float = 0.5,
    language: Optional[str] = None,
    detect_tables: bool = True,
    detect_layout: bool = True,
    background_tasks: BackgroundTasks = BackgroundTasks(),
    task_manager: TaskManager = Depends(get_task_manager)
):
    """
    Process a document with OCR.
    
    Supports various file formats: PDF, images (PNG, JPG, TIFF, etc.)
    Returns a task ID for tracking processing status.
    """
    try:
        # Validate file
        if not file.filename:
            raise HTTPException(status_code=400, detail="No filename provided")
        
        # Check file size
        file_size = 0
        content = await file.read()
        file_size = len(content)
        
        max_size = config.ocr.max_file_size_mb * 1024 * 1024
        if file_size > max_size:
            raise HTTPException(
                status_code=413,
                detail=f"File too large: {file_size} bytes. Max size: {max_size} bytes"
            )
        
        # Generate task ID
        task_id = str(uuid.uuid4())
        
        # Create processing request
        processing_options = OCRProcessingOptions(
            mode=mode,
            confidence_threshold=confidence_threshold,
            language=language,  
            detect_tables=detect_tables,
            detect_layout=detect_layout,
        )
        
        processing_request = OCRProcessingRequest(
            options=processing_options
        )
        
        # Submit task for background processing
        await task_manager.submit_task(
            task_id=task_id,
            file_content=content,
            filename=file.filename,
            options=processing_request.options,
        )
        
        return OCRProcessingResponse(
            task_id=task_id,
            status=ProcessingStatus.PENDING,
            message="Document submitted for processing",
            estimated_completion_time=30  # seconds
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                error={
                    "type": "ProcessingError",
                    "message": f"Failed to submit document for processing: {str(e)}"
                }
            ).dict()
        )


@router.get("/tasks/{task_id}", response_model=OCRResultResponse)
async def get_task_result(
    task_id: str,
    task_manager: TaskManager = Depends(get_task_manager)
):
    """
    Get processing result for a task.
    
    Returns task status and OCR results if completed.
    """
    try:
        task_info = await task_manager.get_task_status(task_id)
        
        if not task_info:
            raise HTTPException(
                status_code=404,
                detail=ErrorResponse(
                    error={
                        "type": "TaskNotFound",
                        "message": f"Task {task_id} not found"
                    }
                ).dict()
            )
        
        # Get result if completed
        result = None
        if task_info.status == ProcessingStatus.COMPLETED:
            result = await task_manager.get_task_result(task_id)
        
        return OCRResultResponse(
            task_id=task_id,
            status=task_info.status,
            result=result,
            error_message=task_info.error_message,
            processing_stats={
                "created_at": task_info.created_at.isoformat() if task_info.created_at else None,
                "started_at": task_info.started_at.isoformat() if task_info.started_at else None,
                "completed_at": task_info.completed_at.isoformat() if task_info.completed_at else None,
                "progress": task_info.progress
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                error={
                    "type": "ResultRetrievalError",
                    "message": f"Failed to retrieve task result: {str(e)}"
                }
            ).dict()
        )


@router.get("/tasks", response_model=List[TaskInfo])
async def list_tasks(
    status: Optional[ProcessingStatus] = None,
    limit: int = 50,
    task_manager: TaskManager = Depends(get_task_manager)
):
    """
    List recent processing tasks with optional status filter.
    """
    try:
        tasks = await task_manager.list_tasks(status=status, limit=limit)
        return tasks
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                error={
                    "type": "TaskListError",
                    "message": f"Failed to list tasks: {str(e)}"
                }
            ).dict()
        )


@router.delete("/tasks/{task_id}")
async def cancel_task(
    task_id: str,
    task_manager: TaskManager = Depends(get_task_manager)
):
    """
    Cancel a pending or running task.
    """
    try:
        success = await task_manager.cancel_task(task_id)
        
        if not success:
            raise HTTPException(
                status_code=404,
                detail=ErrorResponse(
                    error={
                        "type": "TaskNotFound",
                        "message": f"Task {task_id} not found or cannot be cancelled"
                    }
                ).dict()
            )
        
        return {"message": f"Task {task_id} cancelled successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                error={
                    "type": "TaskCancellationError",
                    "message": f"Failed to cancel task: {str(e)}"
                }
            ).dict()
        )


@router.post("/process/sync", response_model=OCRResultResponse)
async def process_document_sync(
    file: UploadFile = File(..., description="Document file to process"),
    mode: OCRMode = OCRMode.FULL_ANALYSIS,
    confidence_threshold: float = 0.5,
    language: Optional[str] = None,
    detect_tables: bool = True,
    detect_layout: bool = True,
    ocr_service: OCRService = Depends(lambda: None)  # Will be replaced with proper DI
):
    """
    Process a document synchronously (for small files).
    
    Returns OCR results immediately without task queuing.
    Use this for small images only to avoid timeouts.
    """
    try:
        # Validate file size (smaller limit for sync processing)
        content = await file.read()
        max_sync_size = 5 * 1024 * 1024  # 5MB for sync processing
        
        if len(content) > max_sync_size:
            raise HTTPException(
                status_code=413,
                detail=f"File too large for synchronous processing. Use async endpoint for files larger than 5MB."
            )
        
        # Get OCR service (proper dependency injection needed)
        from ..app import get_ocr_service
        ocr_service = get_ocr_service()
        
        # Process image
        options = {
            "mode": mode,
            "confidence_threshold": confidence_threshold,
            "language": language,
            "detect_tables": detect_tables,
            "detect_layout": detect_layout,
        }
        
        result = await ocr_service.process_image(content, options)
        
        return OCRResultResponse(
            task_id="sync-" + str(uuid.uuid4())[:8],
            status=ProcessingStatus.COMPLETED,
            result=result,
            processing_stats={
                "processing_time_ms": result.processing_time_ms,
                "file_size_bytes": len(content),
                "mode": mode
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                error={
                    "type": "SyncProcessingError",
                    "message": f"Synchronous processing failed: {str(e)}"
                }
            ).dict()
        )