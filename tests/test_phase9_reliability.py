"""Exercise local API failure paths and serialized optional CPU offload."""
import asyncio
from io import BytesIO
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import UploadFile
from PIL import Image
import pytest

from api.images import MIB, _upload_limit
from api.routes import analyze_group_photo
from api.runtime import RuntimeSettings, run_cpu
from app import app
from scripts.evaluation.phase9_bench import exchange, multipart, setup


@pytest.mark.parametrize("key,value", [("FACEFIND_CPU_EXECUTION", "many"), ("FACEFIND_REQUEST_EVENTS", "yes")])
def test_configuration_fails_clearly_and_keeps_inline_default(key, value):
    assert RuntimeSettings.from_env({}) == RuntimeSettings("inline", False)
    with pytest.raises(ValueError, match=key):
        RuntimeSettings.from_env({key: value})
    with pytest.raises(ValueError, match="FACEFIND_MAX_UPLOAD_MIB"):
        _upload_limit("bad")
    assert _upload_limit("100") == 100*MIB


def test_readiness_and_health_have_independent_contracts():
    async def check():
        async with app.router.lifespan_context(app):
            assert (await exchange("GET", "/api/live"))[2] == {"status": "alive"}
            assert (await exchange("GET", "/api/ready"))[0] == 200
            app.state.active_pipeline_id = None
            status, headers, body = await exchange("GET", "/api/ready")
            assert status == 503 and body == {"status": "unavailable"}
            assert len(headers[b"x-request-id"]) == 32 and headers[b"cache-control"] == b"no-store"
            status, _, body = await exchange("GET", "/api/health")
            assert status == 200 and body["engine_initialized"] is False

    with patch("app.initialize_pipeline", setup):
        asyncio.run(check())


def test_upload_disconnect_invalid_image_and_server_error_are_sanitized(caplog):
    photo = BytesIO()
    Image.new("RGB", (24, 16), (128, 0, 0)).save(photo, format="PNG")
    body = multipart(photo.getvalue())

    def fail(*_):
        raise RuntimeError("sensitive-fixture-text")

    async def check():
        async with app.router.lifespan_context(app):
            app.state.runtime_settings = RuntimeSettings("worker", True)
            invalid, headers, _ = await exchange("POST", "/api/image/preview", multipart(b"invalid"))
            assert invalid == 415 and b"facefind_queue" in headers[b"server-timing"]
            status, _, reply = await exchange("POST", "/api/image/preview", body[:-25], disconnect=True)
            assert status == 400 and "disconnect" in reply["detail"]
            status, _, reply = await exchange("POST", "/api/analyze", body)
            assert status == 500 and "sensitive-fixture-text" not in str(reply)
            assert (await exchange("POST", "/api/image/preview", body))[0] == 200

    with patch("app.initialize_pipeline", setup), patch("api.routes.recognize_image", fail):
        asyncio.run(check())
    assert "sensitive-fixture-text" not in caplog.text


def test_analysis_closes_upload_when_gallery_precondition_fails():
    upload = UploadFile(BytesIO(b"no image needed"))
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(gallery=None)))
    with pytest.raises(Exception, match="reference gallery"):
        asyncio.run(analyze_group_photo(request, upload))
    assert upload.file.closed


def test_worker_finishes_before_cancelled_request_releases_ownership():
    entered, release = Event(), Event()
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(runtime_settings=RuntimeSettings("worker"))))

    def operation():
        entered.set()
        assert release.wait(2.)

    async def check():
        task = asyncio.create_task(run_cpu(request, operation))
        try:
            assert await asyncio.to_thread(entered.wait, 1.)
            task.cancel()
            await asyncio.sleep(.01)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(check())
