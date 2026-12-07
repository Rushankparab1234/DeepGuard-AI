from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.api.routers.analyses import router as analyses_router
from app.api.routers.auth import router as auth_router
from app.api.routers.system import router as system_router
from app.config import settings
from app.database import SessionLocal, initialize_db
from app.models import Analysis, Job
from app.services.analysis_service import cleanup_temporary_artifacts, process_analysis_job_with_session

worker_task: asyncio.Task | None = None
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global worker_task
    settings.validate()
    initialize_db()
    cleanup_temporary_artifacts()
    recover_interrupted_jobs()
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


app = FastAPI(title="DeepGuard AI", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response: Response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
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
        interrupted_jobs = (
            db.query(Job)
            .filter(Job.status.in_(["validating", "processing", "aggregating"]))
            .all()
        )
        for job in interrupted_jobs:
            analysis = db.query(Analysis).filter(Analysis.id == job.analysis_id).one_or_none()
            if job.attempts < settings.max_job_attempts:
                job.status = "queued"
                job.message = "Requeued after an interrupted worker run"
                if analysis is not None:
                    analysis.status = "queued"
            else:
                job.status = "failed"
                job.message = "Maximum attempts reached after worker interruption"
                if analysis is not None:
                    analysis.status = "failed"
                    analysis.result_json = {
                        "status": "failed",
                        "failure_reason": job.message,
                        "detection_status": "not_run",
                    }
        db.commit()


def startup_event() -> None:
    """Backward-compatible startup hook for scripts and tests."""
    settings.validate()
    initialize_db()
    cleanup_temporary_artifacts()
    recover_interrupted_jobs()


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
            job_id = await asyncio.to_thread(discover_next_pending_job_id)
        except Exception:
            logger.exception("Database job discovery failed")
            await asyncio.sleep(5)
            continue

        if job_id is None:
            await asyncio.sleep(1)
            continue

        try:
            await process_analysis_job_async(job_id, worker_owner)
        except Exception:
            logger.exception("Background analysis worker failed for job %s", job_id)
            await asyncio.sleep(1)
            continue

        await asyncio.sleep(1)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "DeepGuard AI API"}
