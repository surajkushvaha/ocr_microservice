"""
Task manager for handling background OCR processing.
Manages task queuing, execution, and result storage.
"""
import asyncio
import json
import time
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any
from concurrent.futures import ThreadPoolExecutor
import logging

from .models import TaskInfo, ProcessingStatus, OCRResult, OCRProcessingOptions
from .config import config
from .ocr_service import OCRService


class TaskManager:
    """
    Manages OCR processing tasks with background execution.
    
    Features:
    - Task queuing and status tracking  
    - Background processing with thread pool
    - Result caching and storage
    - Task cancellation support
    """
    
    def __init__(self, ocr_service: OCRService, max_workers: int = None):
        self.ocr_service = ocr_service
        self.max_workers = max_workers or config.ocr.max_concurrent_tasks
        self.executor = ThreadPoolExecutor(max_workers=self.max_workers)
        
        # Task storage (use Redis in production)
        self.tasks: Dict[str, TaskInfo] = {}
        self.task_results: Dict[str, OCRResult] = {}
        self.active_tasks: Dict[str, asyncio.Task] = {}
        
        self.logger = logging.getLogger(__name__)
        
    async def submit_task(
        self,
        task_id: str,
        file_content: bytes,
        filename: str,
        options: Dict[str, Any]
    ) -> TaskInfo:
        """
        Submit a new OCR processing task.
        
        Args:
            task_id: Unique task identifier
            file_content: Raw file bytes
            filename: Original filename
            options: Processing options
            
        Returns:
            TaskInfo with initial status
        """
        # Create task info
        task_info = TaskInfo(
            task_id=task_id,
            status=ProcessingStatus.PENDING,
            created_at=datetime.utcnow(),
            progress=0.0
        )
        
        self.tasks[task_id] = task_info
        
        # Start background processing
        processing_task = asyncio.create_task(
            self._process_document(task_id, file_content, filename, options)
        )
        self.active_tasks[task_id] = processing_task
        
        self.logger.info(f"Submitted task {task_id} for processing: {filename}")
        return task_info
    
    async def _process_document(
        self,
        task_id: str,
        file_content: bytes,
        filename: str,
        options: Dict[str, Any]
    ):
        """
        Process document in background.
        """
        try:
            # Update status to processing
            task_info = self.tasks[task_id]
            task_info.status = ProcessingStatus.PROCESSING
            task_info.started_at = datetime.utcnow()
            task_info.progress = 10.0
            
            self.logger.info(f"Started processing task {task_id}")
            
            # Process with OCR service
            start_time = time.time()
            
            # Update progress
            task_info.progress = 30.0
            
            # Convert options to dictionary if it's an OCRProcessingOptions object
            if hasattr(options, 'model_dump'):
                # Pydantic v2 method
                options_dict = options.model_dump()
            elif hasattr(options, 'dict'):
                # Pydantic v1 method (fallback)
                options_dict = options.dict()
            else:
                # Already a dictionary
                options_dict = options
            
            # Run OCR processing
            result = await self.ocr_service.process_image(file_content, options_dict)
            
            # Calculate processing time
            processing_time = (time.time() - start_time) * 1000
            result.processing_time_ms = processing_time
            
            # Store result
            self.task_results[task_id] = result
            
            # Update task as completed
            task_info.status = ProcessingStatus.COMPLETED
            task_info.completed_at = datetime.utcnow()
            task_info.progress = 100.0
            
            self.logger.info(f"Completed task {task_id} in {processing_time:.2f}ms")
            
        except asyncio.CancelledError:
            # Task was cancelled
            task_info = self.tasks.get(task_id)
            if task_info:
                task_info.status = ProcessingStatus.FAILED
                task_info.error_message = "Task was cancelled"
                task_info.completed_at = datetime.utcnow()
            
            self.logger.info(f"Task {task_id} was cancelled")
            raise
            
        except Exception as e:
            # Processing failed
            import traceback
            error_details = traceback.format_exc()
            
            task_info = self.tasks.get(task_id)
            if task_info:
                task_info.status = ProcessingStatus.FAILED
                task_info.error_message = str(e)
                task_info.completed_at = datetime.utcnow()
                task_info.progress = 0.0
            
            self.logger.error(f"Task {task_id} failed in _process_document: {e}")
            self.logger.error(f"Full traceback for task {task_id}:\n{error_details}")
            
        finally:
            # Cleanup active task reference
            if task_id in self.active_tasks:
                del self.active_tasks[task_id]
    
    async def get_task_status(self, task_id: str) -> Optional[TaskInfo]:
        """Get task status and information."""
        return self.tasks.get(task_id)
    
    async def get_task_result(self, task_id: str) -> Optional[OCRResult]:
        """Get task processing result."""
        return self.task_results.get(task_id)
    
    async def list_tasks(
        self,
        status: Optional[ProcessingStatus] = None,
        limit: int = 50
    ) -> List[TaskInfo]:
        """
        List tasks with optional status filter.
        
        Args:
            status: Optional status filter
            limit: Maximum number of tasks to return
            
        Returns:
            List of TaskInfo objects
        """
        tasks = list(self.tasks.values())
        
        # Filter by status if specified
        if status:
            tasks = [task for task in tasks if task.status == status]
        
        # Sort by creation time (newest first)
        tasks.sort(key=lambda t: t.created_at, reverse=True)
        
        # Apply limit
        return tasks[:limit]
    
    async def cancel_task(self, task_id: str) -> bool:
        """
        Cancel a pending or running task.
        
        Args:
            task_id: Task to cancel
            
        Returns:
            True if task was cancelled, False if not found or already completed
        """
        task_info = self.tasks.get(task_id)
        if not task_info:
            return False
        
        # Can only cancel pending or processing tasks
        if task_info.status in [ProcessingStatus.COMPLETED, ProcessingStatus.FAILED]:
            return False
        
        # Cancel the asyncio task if it's running
        if task_id in self.active_tasks:
            processing_task = self.active_tasks[task_id]
            processing_task.cancel()
        
        # Update status
        task_info.status = ProcessingStatus.FAILED
        task_info.error_message = "Task cancelled by user"
        task_info.completed_at = datetime.utcnow()
        
        self.logger.info(f"Cancelled task {task_id}")
        return True
    
    async def cleanup_old_tasks(self, max_age_hours: int = 24):
        """
        Clean up old completed tasks to free memory.
        
        Args:
            max_age_hours: Maximum age of tasks to keep
        """
        cutoff_time = datetime.utcnow().timestamp() - (max_age_hours * 3600)
        
        tasks_to_remove = []
        for task_id, task_info in self.tasks.items():
            if (task_info.completed_at and 
                task_info.completed_at.timestamp() < cutoff_time):
                tasks_to_remove.append(task_id)
        
        for task_id in tasks_to_remove:
            del self.tasks[task_id]
            if task_id in self.task_results:
                del self.task_results[task_id]
        
        if tasks_to_remove:
            self.logger.info(f"Cleaned up {len(tasks_to_remove)} old tasks")
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get task manager statistics."""
        total_tasks = len(self.tasks)
        active_tasks = len(self.active_tasks)
        
        status_counts = {}
        for status in ProcessingStatus:
            status_counts[status.value] = sum(
                1 for task in self.tasks.values() 
                if task.status == status
            )
        
        return {
            "total_tasks": total_tasks,
            "active_tasks": active_tasks,
            "max_workers": self.max_workers,
            "status_breakdown": status_counts,
            "memory_usage": {
                "tasks_stored": len(self.tasks),
                "results_cached": len(self.task_results)
            }
        }
    
    async def shutdown(self):
        """Shutdown task manager and cleanup resources."""
        # Cancel all active tasks
        for task_id, processing_task in self.active_tasks.items():
            processing_task.cancel()
        
        # Wait for tasks to complete cancellation
        if self.active_tasks:
            await asyncio.gather(
                *self.active_tasks.values(),
                return_exceptions=True
            )
        
        # Shutdown executor
        self.executor.shutdown(wait=True)
        
        self.logger.info("Task manager shut down successfully")


# Global task manager instance
_task_manager: Optional[TaskManager] = None


def initialize_task_manager(ocr_service: OCRService) -> TaskManager:
    """Initialize global task manager."""
    global _task_manager
    _task_manager = TaskManager(ocr_service)
    return _task_manager


def get_task_manager() -> TaskManager:
    """Get task manager instance (dependency injection)."""
    global _task_manager
    if _task_manager is None:
        raise RuntimeError("Task manager not initialized")
    return _task_manager