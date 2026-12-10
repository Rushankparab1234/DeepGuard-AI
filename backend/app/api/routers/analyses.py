from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from pathlib import Path
from sqlalchemy.orm import Session

from app.api.routers.auth import get_current_user
from app.config import settings
from app.database import get_db
from app.models import Analysis, Job, User
from app.schemas import AnalysisList, AnalysisRead
from app.services.analysis_service import create_analysis_record
from app.services.media_validation import MediaValidationError

router = APIRouter(prefix="/api/v1", tags=["analyses"])


@router.post("/analyses", response_model=AnalysisRead, status_code=status.HTTP_201_CREATED)
async def create_analysis(
    title: str = Form(default="New analysis", max_length=255),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    try:
        analysis = await create_analysis_record(db, current_user, title, file)
    except MediaValidationError as exc:
        status_code = 413 if exc.code == "file_too_large" else 415 if exc.code in {
            "unsupported_extension",
            "unsupported_signature",
            "extension_signature_mismatch",
        } else 400
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    job = db.query(Job).filter(Job.analysis_id == analysis.id).one_or_none()
    if job is None:
        raise HTTPException(status_code=500, detail="Failed to create a background job")
    db.refresh(analysis)
    return analysis


@router.get("/analyses", response_model=AnalysisList)
def list_analyses(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=50),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    offset = (page - 1) * page_size
    total = db.query(Analysis).filter(Analysis.user_id == current_user.id).count()
    items = (
        db.query(Analysis)
        .filter(Analysis.user_id == current_user.id)
        .order_by(Analysis.created_at.desc())
        .offset(offset)
        .limit(page_size)
        .all()
    )
    return {"items": items, "total": total, "page": page, "page_size": page_size}


@router.get("/analyses/{analysis_id}", response_model=AnalysisRead)
def get_analysis(analysis_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    analysis = db.query(Analysis).filter(Analysis.id == analysis_id, Analysis.user_id == current_user.id).one_or_none()
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return analysis


@router.get("/analyses/{analysis_id}/report")
def get_report(analysis_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    analysis = db.query(Analysis).filter(Analysis.id == analysis_id, Analysis.user_id == current_user.id).one_or_none()
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    if analysis.result_json is None:
        raise HTTPException(status_code=202, detail="Report is still being generated")
    return analysis.result_json


@router.delete("/analyses/{analysis_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_analysis(analysis_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    analysis = db.query(Analysis).filter(Analysis.id == analysis_id, Analysis.user_id == current_user.id).one_or_none()
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    try:
        media_path = None
        try:
            media_path = Path(analysis.file_path).resolve()
            media_path.relative_to(settings.storage_dir.resolve())
        except (ValueError, OSError):
            media_path = None
        job = db.query(Job).filter(Job.analysis_id == analysis.id).one_or_none()
        if job is not None:
            if job.status not in {"completed", "failed"}:
                raise HTTPException(status_code=409, detail="Analysis job must be terminal before deletion")
            db.delete(job)
            db.flush()
        db.delete(analysis)
        db.commit()
        if media_path is not None:
            media_path.unlink(missing_ok=True)
    except Exception:
        db.rollback()
        raise
