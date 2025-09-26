"""
OCR Service using PaddleOCR for document processing.
Handles text extraction, bounding boxes, table detection, and layout analysis.
"""
import asyncio
import io
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import logging

import cv2
import numpy as np
from PIL import Image

try:
    from paddleocr import PaddleOCR
    import paddle
    PADDLE_AVAILABLE = True
except ImportError as e:
    PaddleOCR = None
    paddle = None
    PADDLE_AVAILABLE = False

from .models import OCRResult, BoundingBox, TextBlock, TableStructure, LayoutElement


class OCRService:
    """
    OCR Service for processing documents with PaddleOCR.
    
    Features:
    - Text extraction with bounding boxes
    - Table structure detection
    - Layout analysis (titles, paragraphs, lists)
    - Logo and image region detection
    - Multi-language support
    """
    
    def __init__(
        self,
        use_angle_cls: bool = True,
        use_gpu: bool = False,
        lang: str = 'en',
        det_model_dir: Optional[str] = None,
        rec_model_dir: Optional[str] = None,
        cls_model_dir: Optional[str] = None,
        table_model_dir: Optional[str] = None,
    ):
        """Initialize OCR service with PaddleOCR."""
        self.logger = logging.getLogger(__name__)
        self.language = lang  # Store language for later use
        
        # Ensure PaddleOCR is available
        if not PADDLE_AVAILABLE:
            raise ImportError("PaddleOCR is not installed. Please install it using 'pip install paddleocr'.")

        # Force CPU mode by setting use_gpu to False
        self.use_gpu = False

        try:
            # Initialize PaddleOCR for text detection and recognition
            # Using PaddleOCR 3.x API parameters with minimal configuration for CPU mode
            self.ocr = PaddleOCR(
                use_angle_cls=use_angle_cls,
                lang=lang
            )

            self.logger.info("OCR Service initialized in CPU mode.")
            
            # Initialize table structure recognition if available
            self.table_ocr = None
            try:
                from paddleocr import PPStructureV3
                # Use minimal parameters
                structure_params = {}
                if table_model_dir:
                    structure_params['layout_model_dir'] = table_model_dir
                    
                self.table_ocr = PPStructureV3(**structure_params) if structure_params else PPStructureV3()
                self.logger.info("PPStructureV3 initialized successfully for table detection")
            except ImportError:
                self.logger.warning("PPStructureV3 not available. Table detection disabled.")
            except Exception as e:
                self.logger.warning(f"PPStructureV3 initialization failed: {e}. Table detection disabled.")
                self.table_ocr = None
            
            self.logger.info(f"OCR Service initialized with language: {lang}")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize OCR service: {e}")
            raise
    
    async def process_image(
        self,
        image_data: bytes,
        options: Optional[Dict[str, Any]] = None
    ) -> OCRResult:
        """
        Process an image and extract OCR results.
        
        Args:
            image_data: Raw image bytes
            options: Processing options (confidence_threshold, detect_tables, etc.)
        
        Returns:
            OCRResult with text blocks, tables, and layout information
        """
        options = options or {}
        confidence_threshold = options.get('confidence_threshold', 0.5)
        detect_tables = options.get('detect_tables', True)
        detect_layout = options.get('detect_layout', True)
        
        try:
            # Convert bytes to image
            image = self._bytes_to_image(image_data)
            
            # Run OCR in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            
            # Basic text extraction
            ocr_result = await loop.run_in_executor(
                None, self._run_ocr, image
            )
            
            # Extract text blocks with bounding boxes
            text_blocks = self._extract_text_blocks(
                ocr_result, confidence_threshold
            )
            
            # Table detection if enabled
            tables = []
            if detect_tables and self.table_ocr:
                table_results = await loop.run_in_executor(
                    None, self._detect_tables, image
                )
                tables = self._extract_tables(table_results)
            
            # Layout analysis if enabled
            layout_elements = []
            if detect_layout:
                layout_elements = self._analyze_layout(text_blocks, image.shape)
            
            # Calculate overall statistics
            total_text = ' '.join([block.text for block in text_blocks])
            confidence_scores = [block.confidence for block in text_blocks]
            avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0
            
            return OCRResult(
                text_blocks=text_blocks,
                tables=tables,
                layout_elements=layout_elements,
                full_text=total_text,
                confidence=avg_confidence,
                language=self.language,  # Use the stored language
                processing_time_ms=0  # TODO: Add timing
            )
            
        except Exception as e:
            import traceback
            self.logger.error(f"OCR processing failed in process_image: {e}")
            self.logger.error(f"Full traceback:\n{traceback.format_exc()}")
            raise
    
    def _bytes_to_image(self, image_data: bytes) -> np.ndarray:
        """Convert image bytes to OpenCV image, including PDF support."""
        # Check if it's a PDF
        if image_data.startswith(b'%PDF'):
            return self._pdf_to_image(image_data)
            
        try:
            # Try PIL first for better format support
            pil_image = Image.open(io.BytesIO(image_data))
            # Convert to RGB if not already
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            # Convert to OpenCV format (BGR)
            opencv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            return opencv_image
        except Exception as e:
            import traceback
            self.logger.error(f"PIL image decode failed in _bytes_to_image: {e}")
            self.logger.debug(f"PIL traceback:\n{traceback.format_exc()}")
            
            # Fallback to direct OpenCV decoding
            try:
                nparr = np.frombuffer(image_data, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if image is None:
                    self.logger.error("OpenCV decode also failed - image data may be corrupted or unsupported format")
                    raise ValueError("Could not decode image data - both PIL and OpenCV failed")
                self.logger.info("Successfully decoded image using OpenCV fallback")
                return image
            except Exception as cv_error:
                self.logger.error(f"OpenCV decode failed in _bytes_to_image: {cv_error}")
                self.logger.error(f"OpenCV traceback:\n{traceback.format_exc()}")
                raise ValueError(f"Could not decode image data - PIL error: {e}, OpenCV error: {cv_error}")

    def _pdf_to_image(self, pdf_data: bytes) -> np.ndarray:
        """Convert PDF to image using pypdfium2."""
        try:
            import pypdfium2 as pdfium
            
            # Load PDF from bytes
            pdf = pdfium.PdfDocument(pdf_data)
            page = pdf.get_page(0)  # Get first page
            
            # Use lower scale to avoid memory issues
            bitmap = page.render(scale=1.5, rotation=0)  # 1.5x scale
            pil_image = bitmap.to_pil()
            
            # Resize if too large to prevent memory issues
            max_size = 2048
            if pil_image.width > max_size or pil_image.height > max_size:
                pil_image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
                self.logger.info(f"Resized PDF image to {pil_image.size}")
            
            # Convert to numpy array efficiently
            img_array = np.array(pil_image)
            opencv_image = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
            # Cleanup
            page.close()
            pdf.close()
            
            self.logger.info(f"Successfully converted PDF to image: {opencv_image.shape}")
            return opencv_image
            
        except Exception as e:
            import traceback
            self.logger.error(f"PDF conversion failed: {e}")
            self.logger.error(f"PDF conversion traceback:\n{traceback.format_exc()}")
            raise ValueError(f"Could not convert PDF to image: {e}")
    
    def _run_ocr(self, image: np.ndarray) -> Any:
        """Run PaddleOCR on image."""
        return self.ocr.predict(image)
    
    def _detect_tables(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Detect table structures using PPStructureV3."""
        if not self.table_ocr:
            return []
        return self.table_ocr(image)
    
    def _extract_text_blocks(
        self,
        ocr_result: Any,
        confidence_threshold: float
    ) -> List[TextBlock]:
        """Extract text blocks with bounding boxes from OCR results."""
        text_blocks = []
        
        if not ocr_result or not hasattr(ocr_result, 'res'):
            return text_blocks
        
        result_data = ocr_result.res
        
        # Extract bounding boxes and text
        dt_polys = result_data.get('dt_polys', [])
        rec_texts = result_data.get('rec_texts', [])
        rec_scores = result_data.get('rec_scores', [])
        
        # Ensure all arrays have same length
        min_length = min(len(dt_polys), len(rec_texts), len(rec_scores)) if rec_scores else min(len(dt_polys), len(rec_texts))
        
        for i in range(min_length):
            bbox_coords = dt_polys[i]
            text = rec_texts[i] if i < len(rec_texts) else ""
            confidence = rec_scores[i] if rec_scores and i < len(rec_scores) else 0.9
            
            if confidence < confidence_threshold:
                continue
            
            # Create bounding box from polygon
            if len(bbox_coords) >= 4:
                x_coords = [p[0] for p in bbox_coords]
                y_coords = [p[1] for p in bbox_coords]
                
                bbox = BoundingBox(
                    x1=int(min(x_coords)),
                    y1=int(min(y_coords)),
                    x2=int(max(x_coords)),
                    y2=int(max(y_coords))
                )
                
                # Create text block
                text_block = TextBlock(
                    text=text,
                    bbox=bbox,
                    confidence=confidence,
                    block_type="text"
                )
                
                text_blocks.append(text_block)
        
        return text_blocks
    
    def _extract_tables(self, table_results: List[Dict[str, Any]]) -> List[TableStructure]:
        """Extract table structures from PPStructureV3 results."""
        tables = []
        
        for result in table_results:
            if result.get('type') != 'table':
                continue
            
            # Extract table bounding box
            bbox_coords = result.get('bbox', [])
            if len(bbox_coords) < 4:
                continue
            
            bbox = BoundingBox(
                x1=int(bbox_coords[0]),
                y1=int(bbox_coords[1]),
                x2=int(bbox_coords[2]),
                y2=int(bbox_coords[3])
            )
            
            # Extract table cells (if available)
            table_data = result.get('res', {})
            html = table_data.get('html', '')
            
            # TODO: Parse HTML table structure into rows/cells
            # For now, store the HTML representation
            
            table = TableStructure(
                bbox=bbox,
                rows=[],  # TODO: Parse actual rows/cells
                html_representation=html,
                confidence=result.get('confidence', 0.0)
            )
            
            tables.append(table)
        
        return tables
    
    def _analyze_layout(
        self,
        text_blocks: List[TextBlock],
        image_shape: Tuple[int, int, int]
    ) -> List[LayoutElement]:
        """Analyze document layout to identify titles, paragraphs, etc."""
        layout_elements = []
        
        if not text_blocks:
            return layout_elements
        
        # Sort text blocks by vertical position (top to bottom)
        sorted_blocks = sorted(text_blocks, key=lambda b: b.bbox.y1)
        
        height, width = image_shape[:2]
        
        for i, block in enumerate(sorted_blocks):
            element_type = self._classify_text_element(block, width, height, i == 0)
            
            layout_element = LayoutElement(
                element_type=element_type,
                bbox=block.bbox,
                text=block.text,
                confidence=block.confidence
            )
            
            layout_elements.append(layout_element)
        
        return layout_elements
    
    def _classify_text_element(
        self,
        text_block: TextBlock,
        page_width: int,
        page_height: int,
        is_first: bool
    ) -> str:
        """Classify text element type based on position and content."""
        text = text_block.text.strip()
        bbox = text_block.bbox
        
        # Calculate relative position and size
        rel_y = bbox.y1 / page_height
        rel_width = (bbox.x2 - bbox.x1) / page_width
        text_height = bbox.y2 - bbox.y1
        
        # Heuristics for classification
        if is_first and rel_y < 0.2:
            return "title"
        elif text_height > 20 and len(text) < 50:
            return "heading"
        elif text.isupper() and len(text) < 100:
            return "heading"
        elif text.endswith(':') and len(text) < 50:
            return "heading"
        elif rel_width > 0.8:
            return "paragraph"
        elif text.startswith(('•', '-', '*', '1.', '2.', '3.')):
            return "list_item"
        else:
            return "paragraph"


    async def health_check(self) -> Dict[str, Any]:
        """Check if OCR service is healthy and ready."""
        try:
            # Test with a small dummy image
            dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
            dummy_image.fill(255)  # White background
            
            # Add some text-like shape
            cv2.rectangle(dummy_image, (10, 40), (90, 60), (0, 0, 0), -1)
            
            # Convert to bytes
            _, buffer = cv2.imencode('.png', dummy_image)
            image_bytes = buffer.tobytes()
            
            # Process the dummy image
            result = await self.process_image(image_bytes, {'confidence_threshold': 0.1})
            
            return {
                "status": "healthy",
                "ocr_available": True,
                "table_detection": self.table_ocr is not None,
                "language": self.language,
                "test_processing": True
            }
            
        except Exception as e:
            self.logger.error(f"Health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "ocr_available": False
            }