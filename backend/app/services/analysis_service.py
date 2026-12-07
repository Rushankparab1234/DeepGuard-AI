from __future__ import annotations

import logging
import hashlib
import shutil
import tempfile
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path, PureWindowsPath

from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.config import settings
from app.models import Analysis, Job, User
from app.services.media_validation import MediaValidationError, detect_container, validate_video
from app.services.ml import ModelUnavailableError, analyze_preprocessed_video, ensure_model_ready
from app.services.video_preprocessing import preprocess_video

logger = logging.getLogger(__name__)
UPLOAD_CHUNK_BYTES = 1024 * 1024


def recover_expired_jobs(db: Session, max_attempts: int | None = None) -> int:
    """Move expired processing leases back to the queue where retries remain."""
    now = datetime.utcnow()
    limit = max_attempts if max_attempts is not None else settings.max_job_attempts
    expired = (
        db.query(Job)
        .filter(
            Job.status.in_(["validating", "processing", "aggregating"]),
            Job.lease_expires_at.is_not(None),
            Job.lease_expires_at <= now,
        )
        .all()
    )
    recovered = 0
    for job in expired:
        analysis = db.query(Analysis).filter(Analysis.id == job.analysis_id).one_or_none()
        if job.attempts >= limit:
            job.status = "failed"
            job.message = "Maximum attempts reached after lease expiration"
            job.worker_owner = None
            job.lease_expires_at = None
            job.updated_at = now
            if analysis is not None:
                analysis.status = "failed"
                analysis.result_json = {
                    "status": "failed",
                    "failure_reason": job.message,
                    "detection_status": "not_run",
                }
                analysis.updated_at = now
        else:
            job.status = "queued"
            job.message = "Requeued after worker lease expiration"
            job.worker_owner = None
            job.claimed_at = None
            job.lease_expires_at = None
            job.heartbeat_at = None
            job.available_at = now
            job.updated_at = now
            if analysis is not None:
                analysis.status = "queued"
                analysis.updated_at = now
        recovered += 1
    if recovered:
        db.commit()
    return recovered


def claim_job(db: Session, job_id: int, worker_owner: str, lease_seconds: int = 300) -> dict | None:
    """Atomically claim one queued job and return its fencing token."""
    now = datetime.utcnow()
    recover_expired_jobs(db)
    job = db.query(Job).filter(Job.id == job_id).one_or_none()
    if job is None or job.status not in {"queued", "pending"}:
        return None
    if job.available_at is not None and job.available_at > now:
        return None
    if job.attempts >= settings.max_job_attempts:
        job.status = "failed"
        job.message = "Maximum attempts reached"
        job.updated_at = now
        db.commit()
        return None

    generation = int(job.claim_generation or 0) + 1
    result = db.execute(
        Job.__table__.update()
        .where(
            Job.id == job_id,
            Job.status.in_(["queued", "pending"]),
            Job.claim_generation == int(job.claim_generation or 0),
        )
        .values(
            status="processing",
            message="Claimed by background worker",
            attempts=job.attempts + 1,
            worker_owner=worker_owner,
            claimed_at=now,
            lease_expires_at=datetime.fromtimestamp(time.time() + lease_seconds),
            heartbeat_at=now,
            claim_generation=generation,
            available_at=None,
            updated_at=now,
        )
    )
    if result.rowcount != 1:
        db.rollback()
        return None
    db.commit()
    return {"generation": generation, "owner": worker_owner}


def heartbeat_job(db: Session, job_id: int, worker_owner: str, claim_generation: int, lease_seconds: int = 300) -> bool:
    now = datetime.utcnow()
    result = db.execute(
        Job.__table__.update()
        .where(
            Job.id == job_id,
            Job.status.in_(["validating", "processing", "aggregating"]),
            Job.worker_owner == worker_owner,
            Job.claim_generation == claim_generation,
        )
        .values(
            heartbeat_at=now,
            lease_expires_at=datetime.fromtimestamp(time.time() + lease_seconds),
            updated_at=now,
        )
    )
    db.commit()
    return result.rowcount == 1


def validate_claim(db: Session, job_id: int, worker_owner: str, claim_generation: int) -> Job | None:
    job = db.query(Job).filter(
        Job.id == job_id,
        Job.worker_owner == worker_owner,
        Job.claim_generation == claim_generation,
    ).one_or_none()
    if job is None or job.status not in {"validating", "processing", "aggregating"}:
        return None
    return job


def cleanup_temporary_artifacts() -> None:
    storage_root = settings.storage_dir.resolve()
    temporary_root = settings.storage_dir / ".temporary"
    if not temporary_root.exists():
        return
    resolved_temporary_root = temporary_root.resolve()
    try:
        resolved_temporary_root.relative_to(storage_root)
    except ValueError as exc:
        raise RuntimeError("Temporary media directory resolves outside private storage.") from exc
    for artifact in resolved_temporary_root.iterdir():
        if artifact.is_symlink() or artifact.is_file():
            artifact.unlink()
        elif artifact.is_dir():
            shutil.rmtree(artifact)


def _safe_display_name(filename: str | None) -> str:
    name = PureWindowsPath((filename or "upload.mp4").replace("/", "\\")).name
    name = "".join(character for character in name if character.isprintable() and character not in '<>:"/\\|?*')
    return name[:255] or "upload.mp4"


async def _save_upload(file: UploadFile) -> tuple[Path, str, str]:
    storage_root = settings.storage_dir.resolve()
    storage_root.mkdir(parents=True, exist_ok=True)
    original_name = _safe_display_name(file.filename)
    extension = Path(original_name).suffix.lower()
    if extension not in settings.allowed_extensions:
        raise MediaValidationError("unsupported_extension", "Only supported video files can be uploaded.")

    upload_path = storage_root / f"{uuid.uuid4().hex}{extension}"
    digest = hashlib.sha256()
    size = 0
    try:
        with upload_path.open("xb") as destination:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                size += len(chunk)
                if size > settings.max_upload_mb * 1024 * 1024:
                    raise MediaValidationError("file_too_large", "The uploaded file exceeds the configured size limit.")
                digest.update(chunk)
                destination.write(chunk)
        if size == 0:
            raise MediaValidationError("empty_file", "The uploaded media file is empty.")
        detect_container(upload_path)
        return upload_path, digest.hexdigest(), original_name
    except Exception:
        upload_path.unlink(missing_ok=True)
        raise


async def create_analysis_record(db: Session, user: User, title: str, file: UploadFile) -> Analysis:
    saved_path, file_hash, display_name = await _save_upload(file)
    try:
        analysis = Analysis(
            user_id=user.id,
            title=(title or "New analysis")[:255],
            file_name=display_name,
            file_path=str(saved_path),
            file_hash=file_hash,
            status="queued",
            result_json=None,
        )
        db.add(analysis)
        db.flush()
        job = Job(
            analysis_id=analysis.id,
            status="queued",
            message="Awaiting processing",
            attempts=0,
        )
        db.add(job)
        db.flush()
        db.commit()
        return analysis
    except Exception:
        db.rollback()
        saved_path.unlink(missing_ok=True)
        raise


def _update_status(db: Session, analysis: Analysis, job: Job, status: str, message: str) -> None:
    now = datetime.utcnow()
    analysis.status = status
    analysis.updated_at = now
    job.status = status
    job.message = message[:255]
    job.updated_at = now
    db.commit()


def _set_failed(
    db: Session,
    analysis: Analysis,
    job: Job,
    *,
    status: str,
    reason: str,
    preprocessing: dict | None = None,
    validation: dict | None = None,
) -> None:
    now = datetime.utcnow()
    retryable = (
        status == "failed"
        and validation is not None
        and job.attempts < settings.max_job_attempts
    )
    if retryable:
        job.status = "queued"
        job.message = f"Retry scheduled after processing failure (attempt {job.attempts})"
        job.worker_owner = None
        job.claimed_at = None
        job.lease_expires_at = None
        job.heartbeat_at = None
        job.available_at = now + timedelta(seconds=min(60, 5 * (2 ** max(job.attempts - 1, 0))))
        analysis.status = "queued"
        analysis.result_json = None
        analysis.updated_at = now
        job.updated_at = now
        db.commit()
        return
    analysis.status = status
    detection_status = (
        "unavailable"
        if status in {"model_unavailable", "detection_unavailable"}
        else "no_faces"
        if status == "no_faces_detected"
        else "not_run"
    )
    analysis.result_json = {
        "status": status,
        "validation_status": "completed" if validation else "failed",
        "preprocessing_status": "completed" if preprocessing else "not_started",
        "detection_status": detection_status,
        "validation": validation,
        "preprocessing": preprocessing,
        "failure_reason": reason,
    }
    analysis.updated_at = datetime.utcnow()
    job.status = "failed"
    job.message = reason[:255]
    job.updated_at = datetime.utcnow()
    db.commit()


def process_analysis_job(job_id: int, db: Session, worker_owner: str | None = None) -> None:
    worker_owner = worker_owner or f"worker-{uuid.uuid4().hex}"
    claim = claim_job(db, job_id, worker_owner)
    if claim is None:
        return
    claim_generation = claim["generation"]
    job_started_at = time.monotonic()
    job = validate_claim(db, job_id, worker_owner, claim_generation)
    if job is None:
        return
    analysis = db.query(Analysis).filter(Analysis.id == job.analysis_id).one_or_none()
    if analysis is None:
        return

    validation_metadata = None
    preprocessing_metadata = None
    _update_status(db, analysis, job, "validating", "Validating media signature and video metadata")
    try:
        storage_root = settings.storage_dir.resolve()
        media_path = Path(analysis.file_path).resolve()
        try:
            media_path.relative_to(storage_root)
        except ValueError as exc:
            raise MediaValidationError("unsafe_storage_path", "Stored media path is outside private storage.") from exc

        validation = validate_video(
            media_path,
            max_size_bytes=settings.max_upload_mb * 1024 * 1024,
            max_duration_seconds=settings.max_video_duration_seconds,
            max_frame_count=settings.max_video_frames,
            max_processing_seconds=settings.max_processing_seconds,
        )
        if time.monotonic() - job_started_at > settings.max_processing_seconds:
            raise MediaValidationError("processing_time_limit", "Analysis exceeded its configured processing-time limit.")
        validation_metadata = validation.to_dict()
        analysis.file_hash = validation.sha256
        _update_status(db, analysis, job, "processing", "Preprocessing video frames")

        temporary_root = settings.storage_dir / ".temporary"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"analysis-{analysis.id}-", dir=temporary_root) as temporary_dir:
            frame_directory = Path(temporary_dir)
            preprocessing = preprocess_video(
                media_path,
                frame_directory,
                validated_video=validation,
                interval_seconds=settings.frame_sampling_interval_seconds,
                max_frames=settings.max_sampled_frames,
                max_processing_seconds=settings.max_processing_seconds,
            )
            preprocessing_metadata = preprocessing.to_dict()
            if time.monotonic() - job_started_at > settings.max_processing_seconds:
                raise MediaValidationError("processing_time_limit", "Analysis exceeded its configured processing-time limit.")
            _update_status(db, analysis, job, "aggregating", "Loading trained detector and analyzing sampled frames")
            if preprocessing.face_detection == "unavailable":
                detector_reason = next(
                    (
                        error
                        for error in preprocessing.errors
                        if "YuNet" in error
                    ),
                    "YuNet face detector could not be loaded.",
                )
                _set_failed(
                    db,
                    analysis,
                    job,
                    status="detection_unavailable",
                    reason=detector_reason,
                    validation=validation_metadata,
                    preprocessing=preprocessing_metadata,
                )
                return
            if preprocessing.crop_count == 0:
                _set_failed(
                    db,
                    analysis,
                    job,
                    status="no_faces_detected",
                    reason="No valid face crops were detected, so deepfake classification could not be performed.",
                    validation=validation_metadata,
                    preprocessing=preprocessing_metadata,
                )
                return
            try:
                model = ensure_model_ready()
            except ModelUnavailableError as exc:
                _set_failed(
                    db,
                    analysis,
                    job,
                    status="model_unavailable",
                    reason=str(exc),
                    validation=validation_metadata,
                    preprocessing=preprocessing_metadata,
                )
                return

            detection = analyze_preprocessed_video(preprocessing, frame_directory, model)
            if time.monotonic() - job_started_at > settings.max_processing_seconds:
                raise MediaValidationError("processing_time_limit", "Analysis exceeded its configured processing-time limit.")
            analysis.result_json = {
                "status": "completed",
                "validation_status": "completed",
                "preprocessing_status": "completed",
                "detection_status": "completed",
                "validation": validation_metadata,
                "preprocessing": preprocessing_metadata,
                "detection": detection,
                "processing_duration_seconds": round(time.monotonic() - job_started_at, 6),
                "summary": {
                    "frame_count": detection["frame_count"],
                    "model_version": detection["model_version"],
                    "decision_score": detection["aggregates"]["mean"],
                    "risk_label": (
                        "low" if detection["aggregates"]["mean"] < 0.4
                        else "medium" if detection["aggregates"]["mean"] < 0.7
                        else "high"
                    ),
                },
            }
            _update_status(db, analysis, job, "completed", "Analysis completed")
    except (MediaValidationError, OSError, ValueError, RuntimeError) as exc:
        logger.info("Analysis job %s failed: %s", job_id, exc)
        _set_failed(
            db,
            analysis,
            job,
            status="failed",
            reason=str(exc),
            validation=validation_metadata,
            preprocessing=preprocessing_metadata,
        )
    except Exception:
        logger.exception("Unexpected error processing analysis job %s", job_id)
        _set_failed(
            db,
            analysis,
            job,
            status="failed",
            reason="Unexpected processing error; see backend logs.",
            validation=validation_metadata,
            preprocessing=preprocessing_metadata,
        )


def process_analysis_job_with_session(job_id: int, worker_owner: str | None = None) -> None:
    from app.database import SessionLocal

    db = SessionLocal()
    try:
        process_analysis_job(job_id, db, worker_owner)
    finally:
        db.close()
