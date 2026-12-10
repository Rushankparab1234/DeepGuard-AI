from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse, Response

from app.api.routers.auth import router as auth_router
from app.api.routers.analyses import router as analyses_router
from app.api.routers.system import router as system_router
from app.config import settings
from app.database import SessionLocal, initialize_db
from app.models import Job
from app.services.analysis_service import (
    cleanup_temporary_artifacts,
    cleanup_expired_uploads,
    process_analysis_job_with_session,
    recover_expired_jobs,
)
from app.security_controls import ProcessLocalRateLimiter

worker_task: asyncio.Task | None = None
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global worker_task
    settings.validate()
    initialize_db()
    cleanup_temporary_artifacts()
    recover_interrupted_jobs()
    cleanup_expired_uploads_on_startup()
    worker_owner = f"api-worker-{uuid.uuid4().hex}"
    worker_task = asyncio.create_task(worker_loop(worker_owner))
    try:
        yield
    finally:
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title="DeepGuard AI",
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.api_docs_enabled else None,
    redoc_url="/redoc" if settings.api_docs_enabled else None,
    openapi_url="/openapi.json" if settings.api_docs_enabled else None,
)
rate_limiter = ProcessLocalRateLimiter()
app.state.rate_limiter = rate_limiter


@app.exception_handler(RequestValidationError)
async def sanitized_validation_error(
    _request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    safe_errors = [
        {
            key: error[key]
            for key in ("loc", "msg", "type")
            if key in error
        }
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": safe_errors})


@app.middleware("http")
async def security_headers(request: Request, call_next):
    oversized_upload_request = False
    invalid_content_length = False
    if request.method == "POST" and request.url.path == "/api/v1/analyses":
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                request_size = int(content_length)
            except ValueError:
                invalid_content_length = True
            else:
                max_request_bytes = settings.max_upload_mb * 1024 * 1024 + 1024 * 1024
                oversized_upload_request = request_size > max_request_bytes

    rate_rule = None
    if request.method == "POST" and request.url.path in {
        "/api/v1/auth/login",
        "/api/v1/auth/register",
    }:
        rate_rule = (
            "auth",
            settings.auth_rate_limit_per_minute,
            60,
        )
    elif request.method == "POST" and request.url.path == "/api/v1/analyses":
        rate_rule = (
            "upload",
            settings.upload_rate_limit_per_hour,
            3600,
        )

    retry_after = None
    if rate_rule is not None:
        scope, limit, window_seconds = rate_rule
        client_id = request.client.host if request.client is not None else "unknown"
        retry_after = rate_limiter.consume(
            scope,
            client_id,
            limit=limit,
            window_seconds=window_seconds,
        )

    response: Response
    if retry_after is not None:
        response = JSONResponse(
            status_code=429,
            content={"detail": "Too many requests. Please try again later."},
            headers={"Retry-After": str(retry_after)},
        )
    elif invalid_content_length:
        response = JSONResponse(
            status_code=400,
            content={"detail": "Invalid Content-Length header."},
        )
    elif oversized_upload_request:
        response = JSONResponse(
            status_code=413,
            content={"detail": "The uploaded request exceeds the configured size limit."},
        )
    else:
        response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Cache-Control"] = "no-store"
    if settings.environment == "production":
        response.headers["Strict-Transport-Security"] = "max-age=31536000"
    return response
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

app.include_router(system_router)
app.include_router(auth_router)
app.include_router(analyses_router)


def recover_interrupted_jobs() -> None:
    with SessionLocal() as db:
        recover_expired_jobs(db)


def cleanup_expired_uploads_on_startup() -> None:
    if settings.upload_retention_days <= 0:
        return
    with SessionLocal() as db:
        cleanup_expired_uploads(db)


def startup_event() -> None:
    """Backward-compatible startup hook for scripts and tests."""
    settings.validate()
    initialize_db()
    cleanup_temporary_artifacts()
    recover_interrupted_jobs()
    cleanup_expired_uploads_on_startup()


async def process_analysis_job_async(job_id: int, worker_owner: str) -> None:
    await asyncio.to_thread(process_analysis_job_with_session, job_id, worker_owner)


def discover_next_pending_job_id() -> int | None:
    with SessionLocal() as db:
        row = (
            db.query(Job.id)
            .filter(Job.status.in_(["queued", "pending"]))
            .order_by(Job.created_at.asc(), Job.id.asc())
            .limit(1)
            .first()
        )
        return row[0] if row is not None else None


async def worker_loop(worker_owner: str) -> None:
    while True:
        try:
            await asyncio.to_thread(recover_interrupted_jobs)
            job_id = await asyncio.to_thread(discover_next_pending_job_id)
        except Exception as exc:
            logger.error(
                "Database job recovery or discovery failed (%s)",
                type(exc).__name__,
            )
            await asyncio.sleep(5)
            continue

        if job_id is None:
            await asyncio.sleep(1)
            continue

        try:
            await process_analysis_job_async(job_id, worker_owner)
        except Exception as exc:
            logger.error(
                "Background analysis worker failed for job %s (%s)",
                job_id,
                type(exc).__name__,
            )
            await asyncio.sleep(1)
            continue

        await asyncio.sleep(1)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "DeepGuard AI API"}
