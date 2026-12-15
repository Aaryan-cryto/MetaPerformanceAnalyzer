"""FastAPI application factory."""

from __future__ import annotations

import base64
import binascii
import json
import logging
import secrets
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

import mpa
from mpa.api.db import make_engine, make_session_factory
from mpa.api.errors import ApiError, install_error_handlers, problem
from mpa.api.routers import datasets, experiments, jobs, models, results, system
from mpa.api.scheduler import Scheduler
from mpa.migrations import upgrade
from mpa.settings import Mode, Settings, get_settings

API_PREFIX = "/api/v1"
access_log = logging.getLogger("mpa.access")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key in ("request_id", "method", "path", "status", "duration_ms"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)


def _token_ok(authorization: str, token: str) -> bool:
    """Accept ``Bearer <token>``, or HTTP Basic with the token as password (any user name). Browsers send
    Basic credentials with page loads, downloads and event streams alike, so the web app needs no login."""
    scheme, _, value = authorization.partition(" ")
    if scheme.lower() == "basic":
        try:
            value = base64.b64decode(value, validate=True).decode().partition(":")[2]
        except (binascii.Error, UnicodeDecodeError):
            return False
    elif scheme.lower() != "bearer":
        return False
    return secrets.compare_digest(value.encode(), token.encode())


def _refusal(request: Request, settings: Settings) -> Response | None:
    """Checks made before any request body is read."""
    if settings.api_token and request.url.path != f"{API_PREFIX}/system/health":
        auth = request.headers.get("authorization", "")
        if request.method != "OPTIONS" and not _token_ok(auth, settings.api_token.get_secret_value()):
            res = problem(request, 401, "unauthorized", "Send the server's API token.")
            res.headers["WWW-Authenticate"] = 'Basic realm="mpa", charset="UTF-8"'
            return res
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        # Other websites can make a browser send form posts here; browsers always label them with Origin.
        origin = request.headers.get("origin")
        if (
            origin
            and origin not in settings.cors_origins
            and urlsplit(origin).netloc != request.headers.get("host")
        ):
            return problem(request, 403, "forbidden_origin", f"Requests from {origin} are not allowed.")
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > settings.max_upload_bytes + 2**20:  # 1 MiB for form fields
            return problem(
                request,
                413,
                "payload_too_large",
                f"File exceeds the {settings.max_upload_bytes // 2**20} MiB limit.",
            )
    return None


def create_app(
    settings: Settings | None = None, start_scheduler: bool = True, static_dir: Path | None = None
) -> FastAPI:
    settings = settings or get_settings()
    if settings.mode == Mode.HOSTED and not settings.api_token:
        raise RuntimeError("Hosted mode needs MPA_API_TOKEN (at least 16 characters).")
    settings.ensure_dirs()
    upgrade(settings.effective_database_url)
    engine = make_engine(settings.effective_database_url)
    factory = make_session_factory(engine)
    scheduler = Scheduler(settings, factory)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if start_scheduler:
            scheduler.start()
        try:
            yield
        finally:
            if start_scheduler:
                scheduler.stop()
            engine.dispose()

    app = FastAPI(
        title="MetaPerformanceAnalyzer API",
        version=mpa.__version__,
        lifespan=lifespan,
        docs_url=f"{API_PREFIX}/docs",
        openapi_url=f"{API_PREFIX}/openapi.json",
        redoc_url=None,
    )
    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = factory
    app.state.scheduler = scheduler

    if settings.mode == Mode.LOCAL or settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
            allow_credentials=False,
        )

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = rid
        t0 = time.perf_counter()
        response = _refusal(request, settings) or await call_next(request)
        response.headers["X-Request-ID"] = rid
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path.startswith(API_PREFIX) and not request.url.path.endswith("/stream"):
            access_log.info(
                "request",
                extra={
                    "request_id": rid,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                },
            )
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts, www_redirect=False)
    install_error_handlers(app)
    for r in (models.router, datasets.router, experiments.router, jobs.router, results.router, system.router):
        app.include_router(r, prefix=API_PREFIX)

    if static_dir is not None and (static_dir / "index.html").exists():
        index = static_dir / "index.html"
        root = static_dir.resolve()

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str) -> FileResponse:
            if path == "api" or path.startswith("api/"):
                raise ApiError(404, "not_found", f"No API route /{path}.")
            candidate = (static_dir / path).resolve()
            if path and candidate.is_file() and candidate.is_relative_to(root):
                return FileResponse(candidate)
            return FileResponse(index)

    return app
