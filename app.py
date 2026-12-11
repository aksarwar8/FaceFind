
from contextlib import asynccontextmanager
from asyncio import Lock
import json
import logging
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.routes import router
from api.runtime import DEFAULT_RUNTIME, RuntimeSettings
from face_engine.configuration import DEFAULT_PIPELINE_ID, initialize_pipeline


BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.operation_lock = Lock()
    app.state.runtime_settings = RuntimeSettings.from_env()
    app.state.pipeline_bundles = {}
    app.state.gallery_cache = {}
    app.state.pending_cache = {}
    app.state.active_pipeline_id = None
    app.state.gallery = None
    app.state.pending_references = []
    app.state.gallery_errors = []
    app.state.gallery_build_errors = []
    app.state.gallery_timings = {}
    app.state.startup_error = None
    app.state.fallback_reason = None
    requested_pipeline = os.environ.get("FACEFIND_DEFAULT_PIPELINE", DEFAULT_PIPELINE_ID)
    initialize_pipeline(app, requested_pipeline)
    if app.state.active_pipeline_id:
        print(f"FaceFind offline recognition engine initialized: {app.state.active_pipeline_id}.")
        if app.state.fallback_reason:
            print("Pipeline fallback. See /api/health for the model status.")
    else:
        print("FaceFind recognition engine unavailable. See /api/health for the model status.")

    yield

    print("FaceFind application shutting down.")
app = FastAPI(
    title="FaceFind",
    description="Offline group photo face recognition system",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
)


app.mount(
    "/static",
    StaticFiles(directory=WEB_DIR),
    name="static"
)

app.include_router(router)


@app.middleware("http")
async def serialize_engine_operations(request, call_next):
    if not request.url.path.startswith("/api/"):
        return await call_next(request)
    started = perf_counter()
    request_id = uuid4().hex
    queue_ms = None
    # Prevent browser sites from posting forms to the unauthenticated local API.
    origin = request.headers.get("origin")
    if request.url.hostname not in {"127.0.0.1", "localhost", "::1"} or (
        origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}"
    ):
        response = JSONResponse({"detail": "FaceFind accepts requests from its local origin."}, status_code=403)
    else:
        try:
            if request.method == "POST":
                async with request.app.state.operation_lock:
                    queue_ms = (perf_counter()-started)*1000
                    response = await _execute_post(request, call_next)
            else:
                response = await call_next(request)
        except Exception:
            logger.error("FaceFind API operation failed (%s).", request_id)
            response = JSONResponse({"detail": "The local backend could not complete this operation."}, status_code=500)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Request-ID"] = request_id
    if queue_ms is not None:
        response.headers.append("Server-Timing", f"facefind_queue;dur={queue_ms:.3f}")
    app_state = request.scope.get("app")
    settings = getattr(getattr(app_state, "state", None), "runtime_settings", DEFAULT_RUNTIME)
    if settings.request_events:
        route = getattr(request.scope.get("route"), "path", None)
        status = response.status_code
        logger.info("%s", json.dumps({"event": "api_request", "id": request_id, "route": route,
                                     "method": request.method, "status": status,
                                     "category": "server_error" if status >= 500 else
                                     "request_error" if status >= 400 else "ok",
                                     "duration_ms": round((perf_counter()-started)*1000, 3),
                                     "queue_ms": None if queue_ms is None else round(queue_ms, 3)}))
    return response


async def _execute_post(request, call_next):
    state = request.app.state
    expected_pipeline = request.headers.get("X-FaceFind-Pipeline")
    expected_gallery = request.headers.get("X-FaceFind-Gallery")
    conflicting_pipeline = expected_pipeline is not None and expected_pipeline != (state.active_pipeline_id or "")
    revision = (state.gallery or {}).get("revision") or ""
    conflicting_gallery = expected_gallery is not None and expected_gallery != revision
    if conflicting_pipeline or conflicting_gallery:
        return JSONResponse({"detail": "The engine or gallery changed. Refresh status and try again."}, status_code=409)
    return await call_next(request)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB_DIR / "index.html")
