import hashlib
import io
import json
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from torchvision import models

import app.database as database
import app.services.analysis_service as analysis_service
from app.config import settings
from app.main import app
from app.models import Analysis, Job
from app.security import create_access_token
from app.services.ml import _MODEL_CACHE
from app.services.analysis_service import process_analysis_job
from app.services.video_preprocessing import PreprocessingResult, SampledFrame


@pytest.fixture
def api_context(tmp_path, monkeypatch):
    database_path = tmp_path / "workflow.db"
    engine = create_engine(
        f"sqlite:///{database_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    database._register_sqlite_foreign_key_listener(engine)
    database.Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    storage_dir = tmp_path / "private-storage"
    storage_dir.mkdir()
    monkeypatch.setattr(settings, "storage_dir", storage_dir)

    def override_get_db():
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[database.get_db] = override_get_db
    client = TestClient(app)
    try:
        yield client, session_factory, storage_dir
    finally:
        client.close()
        app.dependency_overrides.pop(database.get_db, None)
        engine.dispose()


@pytest.fixture
def blank_video(tmp_path):
    path = tmp_path / "blank.mp4"
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (128, 128),
    )
    if not writer.isOpened():
        pytest.fail("OpenCV could not create the synthetic MP4 fixture")
    for _ in range(10):
        writer.write(np.full((128, 128, 3), 255, dtype=np.uint8))
    writer.release()
    assert path.is_file() and path.stat().st_size > 0
    return path


def _register_and_login(client, email):
    password = "StrongPass123"
    response = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert response.status_code == 201, response.text
    response = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _upload(client, headers, video_path: Path):
    with video_path.open("rb") as video_file:
        return client.post(
            "/api/v1/analyses",
            files={"file": (video_path.name, video_file.read(), "video/mp4")},
            data={"title": "Synthetic workflow"},
            headers=headers,
        )


@pytest.mark.integration
def test_invalid_jwt_subject_is_rejected_with_unauthorized(api_context):
    client, _, _ = api_context
    response = client.get(
        "/api/v1/auth/users/me",
        headers={"Authorization": f"Bearer {create_access_token('not-a-user-id')}"},
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid token"


@pytest.mark.integration
def test_upload_runs_cpu_classifier_and_returns_completed_report(
    api_context,
    blank_video,
    tmp_path,
    monkeypatch,
):
    client, session_factory, _ = api_context
    headers = _register_and_login(client, f"classifier-{uuid4().hex}@example.com")

    checkpoint = tmp_path / "synthetic-classifier.pt"
    torch.manual_seed(42)
    model = models.mobilenet_v3_small(weights=None, num_classes=2)
    torch.save(model.state_dict(), checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    checkpoint.with_suffix(".json").write_text(
        json.dumps(
            {
                "architecture": "mobilenet_v3_small",
                "class_mapping": {"authentic": 0, "manipulated": 1},
                "model_version": "synthetic-workflow-test",
                "checkpoint_sha256": digest,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "model_path", checkpoint)
    _MODEL_CACHE.clear()

    def deterministic_preprocessing(_video_path, output_dir, **_kwargs):
        crop = output_dir / "synthetic-face.jpg"
        assert cv2.imwrite(
            str(crop),
            np.full((224, 224, 3), 127, dtype=np.uint8),
        )
        return PreprocessingResult(
            status="completed",
            video={"frame_count": 1},
            frames=[
                SampledFrame(
                    frame_index=0,
                    timestamp_seconds=0.0,
                    file_name="frame-0.jpg",
                    faces=[{"crop_file": crop.name}],
                )
            ],
            errors=[],
            face_detection="configured",
            face_count=1,
            no_face_frames=0,
            crop_count=1,
        )

    monkeypatch.setattr(
        analysis_service,
        "preprocess_video",
        deterministic_preprocessing,
    )
    upload = _upload(client, headers, blank_video)
    assert upload.status_code == 201, upload.text
    analysis_id = upload.json()["id"]

    with session_factory() as session:
        job_id = session.query(Job.id).filter(Job.analysis_id == analysis_id).scalar()
        process_analysis_job(job_id, session, "classifier-worker")
        analysis = session.query(Analysis).filter(Analysis.id == analysis_id).one()
        session.refresh(analysis)
        assert analysis.status == "completed"
        assert analysis.result_json["detection_status"] == "completed"
        assert analysis.result_json["detection"]["checkpoint_sha256"] == digest

    report = client.get(
        f"/api/v1/analyses/{analysis_id}/report",
        headers=headers,
    )
    assert report.status_code == 200
    payload = report.json()
    assert payload["status"] == "completed"
    assert payload["detection"]["classification"] in {"authentic", "manipulated"}
    assert payload["detection"]["calibration"] == "uncalibrated"
    assert payload["detection"]["checkpoint_sha256"] == digest
    _MODEL_CACHE.clear()


@pytest.mark.integration
def test_registration_upload_processing_report_history_isolation_and_deletion(
    api_context,
    blank_video,
    tmp_path,
):
    client, session_factory, storage_dir = api_context
    owner_headers = _register_and_login(client, f"owner-{uuid4().hex}@example.com")
    other_headers = _register_and_login(client, f"other-{uuid4().hex}@example.com")

    profile = client.get("/api/v1/auth/users/me", headers=owner_headers)
    assert profile.status_code == 200
    assert profile.json()["email"].startswith("owner-")

    first_upload = _upload(client, owner_headers, blank_video)
    assert first_upload.status_code == 201, first_upload.text
    first_analysis = first_upload.json()
    assert first_analysis["status"] == "queued"
    analysis_id = first_analysis["id"]

    history = client.get("/api/v1/analyses", headers=owner_headers)
    assert history.status_code == 200
    assert history.json()["total"] == 1
    assert history.json()["items"][0]["id"] == analysis_id
    assert client.get("/api/v1/analyses", headers=other_headers).json()["total"] == 0
    assert client.get(
        f"/api/v1/analyses/{analysis_id}",
        headers=other_headers,
    ).status_code == 404
    assert client.get(
        f"/api/v1/analyses/{analysis_id}/report",
        headers=other_headers,
    ).status_code == 404
    assert client.delete(
        f"/api/v1/analyses/{analysis_id}",
        headers=other_headers,
    ).status_code == 404

    with session_factory() as session:
        analysis = session.query(Analysis).filter(Analysis.id == analysis_id).one()
        stored_path = Path(analysis.file_path)
        assert stored_path.parent == storage_dir.resolve()
        job_id = session.query(Job.id).filter(Job.analysis_id == analysis_id).scalar()
        assert stored_path.is_file()
        process_analysis_job(job_id, session, "workflow-worker")
        session.refresh(analysis)
        assert analysis.status == "no_faces_detected"
        assert analysis.result_json["detection_status"] == "no_faces"

    report = client.get(
        f"/api/v1/analyses/{analysis_id}/report",
        headers=owner_headers,
    )
    assert report.status_code == 200
    assert report.json()["status"] == "no_faces_detected"
    refreshed = client.get(f"/api/v1/analyses/{analysis_id}", headers=owner_headers)
    assert refreshed.json()["status"] == "no_faces_detected"

    corrupt_source = tmp_path / "corrupt.mp4"
    corrupt_source.write_bytes(blank_video.read_bytes())
    second_upload = _upload(client, owner_headers, corrupt_source)
    assert second_upload.status_code == 201, second_upload.text
    failed_id = second_upload.json()["id"]
    with session_factory() as session:
        failed_analysis = session.query(Analysis).filter(Analysis.id == failed_id).one()
        Path(failed_analysis.file_path).write_bytes(b"corrupt media after upload")
        job_id = session.query(Job.id).filter(Job.analysis_id == failed_id).scalar()
        process_analysis_job(job_id, session, "workflow-worker")
        session.refresh(failed_analysis)
        assert failed_analysis.status == "failed"
        assert failed_analysis.result_json["failure_reason"]

    failed_report = client.get(
        f"/api/v1/analyses/{failed_id}/report",
        headers=owner_headers,
    )
    assert failed_report.status_code == 200
    assert failed_report.json()["status"] == "failed"

    invalid_upload = client.post(
        "/api/v1/analyses",
        files={"file": ("invalid.mp4", io.BytesIO(b"not a video"), "video/mp4")},
        data={"title": "Invalid upload"},
        headers=owner_headers,
    )
    assert invalid_upload.status_code == 415

    delete = client.delete(f"/api/v1/analyses/{analysis_id}", headers=owner_headers)
    assert delete.status_code == 204
    assert not stored_path.exists()
    assert client.get(f"/api/v1/analyses/{analysis_id}", headers=owner_headers).status_code == 404
    remaining = client.get("/api/v1/analyses", headers=owner_headers)
    assert remaining.status_code == 200
    assert remaining.json()["total"] == 1
