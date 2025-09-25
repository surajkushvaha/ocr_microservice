"""
Basic tests for OCR microservice.
"""
import pytest
import asyncio
from pathlib import Path

from src.config import config
from src.ocr_service import OCRService
from src.models import OCRMode


@pytest.fixture
def sample_image_bytes():
    """Create a simple test image."""
    import cv2
    import numpy as np
    
    # Create a simple image with text
    image = np.ones((200, 400, 3), dtype=np.uint8) * 255  # White background
    
    # Add some black rectangles to simulate text
    cv2.rectangle(image, (50, 80), (150, 100), (0, 0, 0), -1)  # Simulate text
    cv2.rectangle(image, (200, 80), (350, 100), (0, 0, 0), -1)  # More text
    
    # Encode as PNG
    _, buffer = cv2.imencode('.png', image)
    return buffer.tobytes()


@pytest.mark.asyncio
async def test_ocr_service_initialization():
    """Test OCR service can be initialized."""
    ocr_service = OCRService(
        use_gpu=False,
        lang='en'
    )
    
    health = await ocr_service.health_check()
    assert health["status"] == "healthy"
    assert health["ocr_available"] is True


@pytest.mark.asyncio
async def test_ocr_processing(sample_image_bytes):
    """Test basic OCR processing."""
    ocr_service = OCRService(use_gpu=False, lang='en')
    
    options = {
        "confidence_threshold": 0.1,  # Lower threshold for test image
        "detect_tables": False,
        "detect_layout": True,
    }
    
    result = await ocr_service.process_image(sample_image_bytes, options)
    
    assert result is not None
    assert result.confidence >= 0.0
    assert result.language == 'en'
    assert isinstance(result.text_blocks, list)


def test_config_loading():
    """Test configuration loading."""
    assert config.service_name == "ocr-microservice"
    assert config.version == "0.1.0"
    assert config.ocr.default_language == "en"
    assert config.host == "0.0.0.0"
    assert config.port == 8000


if __name__ == "__main__":
    # Run basic health check
    async def main():
        print("Running basic OCR service test...")
        
        try:
            ocr_service = OCRService(use_gpu=False, lang='en')
            health = await ocr_service.health_check()
            print(f"OCR Health Check: {health}")
            
            if health["status"] == "healthy":
                print("✅ OCR service is working correctly!")
                return True
            else:
                print("❌ OCR service health check failed")
                return False
                
        except Exception as e:
            print(f"❌ Error testing OCR service: {e}")
            return False
    
    # Run the test
    result = asyncio.run(main())
    exit(0 if result else 1)