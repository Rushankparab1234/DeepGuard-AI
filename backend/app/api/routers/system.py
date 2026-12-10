
import logging

from fastapi import APIRouter, HTTPException
from sqlalchemy import text

from app.config import settings
from app.database import SessionLocal
from app.services.ml import ModelUnavailableError, ensure_model_ready

router = APIRouter(tags=["system"])
logger = logging.getLogger(__name__)


@router.get("/api/v1/health")
def health_check():
    """Check whether the API process is running."""
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
    }


@router.get("/api/v1/ready")
def readiness_check():
    """Check whether the API can accept media analysis requests."""
    db = None

    try:
        db = SessionLocal()
        db.execute(text("SELECT 1"))
    except Exception as exc:
        logger.error(
            "Database readiness check failed (%s)",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "database": "unavailable",
                "model": "not_checked",
                "message": "Database connection is unavailable.",
            },
        ) from exc
    finally:
        if db is not None:
            db.close()

    try:
        model_bundle = ensure_model_ready()
    except ModelUnavailableError as exc:
        logger.error(
            "Model readiness check failed (%s)",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "database": "ok",
                "model": "unavailable",
                "detection": "unavailable",
                "message": "A compatible trained model is not available.",
            },
        ) from exc
    except Exception as exc:
        logger.error(
            "Unexpected model readiness failure (%s)",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "database": "ok",
                "model": "unavailable",
                "detection": "unavailable",
                "message": "Model readiness could not be verified.",
            },
        ) from exc

    return {
        "status": "ready",
        "database": "ok",
        "model": model_bundle.version,
        "detection": "available",
        "message": "System ready for media analysis",
    }
