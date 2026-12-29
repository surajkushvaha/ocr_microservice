"""
Tests for access control and upload limits. They do not load the OCR models.
"""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src import app as app_module
from src.config import config
from src.models import OCRResult
from src.ocr_service import ImageTooLargeError, OCRService
from src.task_manager import TaskManager, TooManyTasksError

RESULT = OCRResult(
    text_blocks=[], full_text="hi", confidence=1.0, language="en", processing_time_ms=0
)


class FakeOCRService:
    async def process_image(self, image_data, options=None):
        assert options.get("confidence_threshold") == 0.5
        if image_data == b"broken":
            raise RuntimeError("secret path /srv/models")
        return RESULT.model_copy()


def client(host: str) -> TestClient:
    # No "with": the lifespan would load the real models.
    return TestClient(app_module.app, client=(host, 1234))


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    monkeypatch.setattr(config, "api_key", None)
    monkeypatch.setattr(app_module, "ocr_service", FakeOCRService())


def upload(host="127.0.0.1", content=b"img", **kwargs):
    return client(host).post(
        "/api/v1/ocr/process/sync", files={"file": ("a.png", content)}, **kwargs
    )


def test_without_key_only_local_callers_are_served():
    assert upload().status_code == 200
    assert upload(host="10.0.0.5").status_code == 403


def test_key_is_required_once_set(monkeypatch):
    monkeypatch.setattr(config, "api_key", "k3y")
    assert upload().status_code == 401
    assert upload(headers={"X-API-Key": "wrong"}).status_code == 401
    assert upload(host="10.0.0.5", headers={"X-API-Key": "k3y"}).status_code == 200


def test_unknown_web_origins_get_no_cors_headers():
    response = client("127.0.0.1").get("/alive", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers


def test_large_uploads_are_refused():
    assert upload(content=b"x" * (5 * 1024 * 1024 + 1)).status_code == 413


def test_errors_do_not_leak_details():
    response = upload(content=b"broken")
    assert response.status_code == 500
    assert "secret" not in response.text


def test_images_with_too_many_pixels_are_refused():
    buffer = io.BytesIO()
    Image.new("1", (10_000, 6_000)).save(buffer, "PNG")
    with pytest.raises(ImageTooLargeError):
        OCRService._bytes_to_image(None, buffer.getvalue())


@pytest.mark.asyncio
async def test_background_task_finishes_and_queue_is_bounded(monkeypatch):
    manager = TaskManager(FakeOCRService())
    options = {"confidence_threshold": 0.5}
    await manager.submit_task("a", b"img", "a.png", options)
    await manager.active_tasks["a"]
    assert (await manager.get_task_result("a")).full_text == "hi"

    monkeypatch.setattr("src.task_manager.MAX_ACTIVE_TASKS", 1)
    await manager.submit_task("b", b"img", "b.png", options)
    with pytest.raises(TooManyTasksError):
        await manager.submit_task("c", b"img", "c.png", options)
    await manager.shutdown()
