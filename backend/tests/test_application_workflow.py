import hashlib
import io
import json
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from jose import jwt
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from torchvision import models

import app.database as database
import app.services.analysis_service as analysis_service
from app.config import settings
from app.main import app
from app.models import Analysis, Job, User
from app.security import (
    create_access_token,
    pwd_context,
    verify_password_and_update,
)
from app.services.ml import _MODEL_CACHE
from app.services.analysis_service import cleanup_expired_uploads, process_analysis_job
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
    app.state.rate_limiter.clear()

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
        app.state.rate_limiter.clear()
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
    assert response.status_code == 200, response.text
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
    assert response.json()["detail"] == "Invalid authentication credentials."


@pytest.mark.integration
def test_authentication_rejects_missing_expired_malformed_and_wrong_signature(api_context):
    client, _, _ = api_context
    valid_expiry = datetime.utcnow() + timedelta(minutes=5)
    expired = datetime.utcnow() - timedelta(minutes=5)
    tokens = [
        "malformed-token",
        jwt.encode({"sub": "1"}, settings.secret_key, algorithm=settings.algorithm),
        jwt.encode({"sub": "1", "exp": expired}, settings.secret_key, algorithm=settings.algorithm),
        jwt.encode(
            {"sub": "1", "exp": valid_expiry},
            "wrong-signing-secret-that-is-long-enough",
            algorithm=settings.algorithm,
        ),
    ]

    responses = [
        client.get(
            "/api/v1/auth/users/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        for token in tokens
    ]

    assert all(response.status_code == 401 for response in responses)
    assert {
        response.json()["detail"]
        for response in responses
    } == {"Invalid authentication credentials."}
    unauthenticated = client.get("/api/v1/auth/users/me")
    assert unauthenticated.status_code == 401
    assert unauthenticated.json()["detail"] == "Invalid authentication credentials."


@pytest.mark.integration
def test_duplicate_registration_has_same_response_and_does_not_store_plaintext(api_context):
    client, session_factory, _ = api_context
    email = f"duplicate-{uuid4().hex}@example.com"
    first = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "StrongPass123"},
    )
    second = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "DifferentPass456"},
    )

    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert "already exists" not in first.text.lower()
    with session_factory() as session:
        assert session.query(User).filter(User.email == email).count() == 1
        stored_user = session.query(User).filter(User.email == email).one()
        assert stored_user.password_hash not in {"StrongPass123", "DifferentPass456"}
        assert pwd_context.verify("StrongPass123", stored_user.password_hash)


@pytest.mark.integration
def test_login_failures_use_same_response_for_unknown_user_and_wrong_password(api_context):
    client, _, _ = api_context
    email = f"known-{uuid4().hex}@example.com"
    registered = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "StrongPass123"},
    )
    assert registered.status_code == 200

    wrong_password = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "WrongPass456"},
    )
    unknown_user = client.post(
        "/api/v1/auth/login",
        json={"email": f"unknown-{uuid4().hex}@example.com", "password": "WrongPass456"},
    )

    assert wrong_password.status_code == unknown_user.status_code == 401
    assert wrong_password.json() == unknown_user.json()


@pytest.mark.integration
def test_login_with_malformed_stored_hash_returns_generic_unauthorized(api_context):
    client, session_factory, _ = api_context
    email = f"malformed-{uuid4().hex}@example.com"
    with session_factory() as session:
        session.add(
            User(
                email=email,
                password_hash="$pbkdf2-sha256$unsupported-format",
            )
        )
        session.commit()

    response = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "StrongPass123"},
    )

    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid authentication credentials."}


def test_legacy_password_hash_is_upgraded_on_successful_verification():
    legacy_hash = pwd_context.handler("pbkdf2_sha256").using(rounds=29000).hash(
        "LegacyPassword123"
    )

    verified, updated_hash = verify_password_and_update(
        "LegacyPassword123",
        legacy_hash,
    )

    assert verified
    assert updated_hash is not None
    assert updated_hash != legacy_hash
    assert not pwd_context.needs_update(updated_hash)


@pytest.mark.parametrize(
    "malformed_hash",
    [
        "not-a-passlib-hash",
        "$pbkdf2-sha256$unsupported-format",
        "$2b$12$malformed",
    ],
)
def test_malformed_and_unsupported_password_hashes_are_rejected_safely(
    malformed_hash,
):
    verified, updated_hash = verify_password_and_update(
        "StrongPass123",
        malformed_hash,
    )

    assert verified is False
    assert updated_hash is None


@pytest.mark.integration
def test_validation_error_does_not_echo_password_input(api_context):
    client, _, _ = api_context
    sensitive_input = "not-a-plaintext-password-to-echo"
    response = client.post(
        "/api/v1/auth/register",
        json={"email": "not-an-email", "password": {"secret": sensitive_input}},
    )

    assert response.status_code == 422
    assert sensitive_input not in response.text
    assert '"input"' not in response.text


@pytest.mark.integration
def test_cors_allows_configured_origin_and_rejects_unconfigured_origin(api_context):
    client, _, _ = api_context
    allowed = client.get(
        "/api/v1/health",
        headers={"Origin": settings.cors_origins[0]},
    )
    rejected = client.get(
        "/api/v1/health",
        headers={"Origin": "https://untrusted.example"},
    )

    assert allowed.headers["access-control-allow-origin"] == settings.cors_origins[0]
    assert "access-control-allow-origin" not in rejected.headers


@pytest.mark.integration
def test_authentication_and_upload_endpoints_are_rate_limited(api_context, monkeypatch):
    client, _, _ = api_context
    monkeypatch.setattr(settings, "auth_rate_limit_per_minute", 1)
    first_auth = client.post(
        "/api/v1/auth/login",
        json={"email": "missing@example.com", "password": "StrongPass123"},
    )
    limited_auth = client.post(
        "/api/v1/auth/register",
        json={"email": "new@example.com", "password": "StrongPass123"},
    )
    assert first_auth.status_code == 401
    assert limited_auth.status_code == 429
    assert int(limited_auth.headers["retry-after"]) > 0

    app.state.rate_limiter.clear()
    monkeypatch.setattr(settings, "upload_rate_limit_per_hour", 1)
    first_upload = client.post("/api/v1/analyses")
    limited_upload = client.post("/api/v1/analyses")
    assert first_upload.status_code != 429
    assert limited_upload.status_code == 429


@pytest.mark.integration
def test_upload_content_length_is_rejected_before_multipart_parsing(api_context, monkeypatch):
    client, _, _ = api_context
    monkeypatch.setattr(settings, "max_upload_mb", 1)

    response = client.post(
        "/api/v1/analyses",
        content=b"",
        headers={"Content-Length": str(3 * 1024 * 1024)},
    )

    assert response.status_code == 413
    assert response.json()["detail"] == (
        "The uploaded request exceeds the configured size limit."
    )


@pytest.mark.integration
def test_upload_retention_only_removes_old_terminal_media_and_preserves_reports(
    api_context,
    monkeypatch,
    tmp_path,
):
    _, session_factory, storage_dir = api_context
    monkeypatch.setattr(settings, "upload_retention_days", 30)
    old_date = datetime.utcnow() - timedelta(days=31)
    terminal_media = storage_dir / "terminal.mp4"
    active_media = storage_dir / "active.mp4"
    terminal_media.write_bytes(b"synthetic terminal media")
    active_media.write_bytes(b"synthetic active media")

    with session_factory() as session:
        user = User(email=f"retention-{uuid4().hex}@example.com", password_hash="hash")
        session.add(user)
        session.flush()
        terminal_analysis = Analysis(
            user_id=user.id,
            title="Terminal record",
            file_name="terminal.mp4",
            file_path=str(terminal_media),
            file_hash="terminal-hash",
            status="completed",
            result_json={"status": "completed", "summary": {"frame_count": 1}},
            created_at=old_date,
            updated_at=old_date,
        )
        active_analysis = Analysis(
            user_id=user.id,
            title="Active record",
            file_name="active.mp4",
            file_path=str(active_media),
            file_hash="active-hash",
            status="processing",
            created_at=old_date,
            updated_at=old_date,
        )
        session.add_all([terminal_analysis, active_analysis])
        session.flush()
        session.add_all(
            [
                Job(analysis_id=terminal_analysis.id, status="completed", attempts=1),
                Job(analysis_id=active_analysis.id, status="processing", attempts=1),
            ]
        )
        session.commit()

        assert cleanup_expired_uploads(session) == 1
        session.refresh(terminal_analysis)
        session.refresh(active_analysis)

        assert terminal_analysis.file_path == ""
        assert terminal_analysis.status == "completed"
        assert terminal_analysis.result_json == {
            "status": "completed",
            "summary": {"frame_count": 1},
        }
        assert active_analysis.file_path == str(active_media)
        assert active_analysis.status == "processing"
        assert not terminal_media.exists()
        assert active_media.is_file()


@pytest.mark.integration
def test_upload_retention_skips_files_outside_storage_root(api_context, monkeypatch, tmp_path):
    _, session_factory, _ = api_context
    monkeypatch.setattr(settings, "upload_retention_days", 30)
    outside_media = tmp_path / "outside.mp4"
    outside_media.write_bytes(b"outside")
    old_date = datetime.utcnow() - timedelta(days=31)

    with session_factory() as session:
        user = User(email=f"outside-{uuid4().hex}@example.com", password_hash="hash")
        session.add(user)
        session.flush()
        analysis = Analysis(
            user_id=user.id,
            title="Outside",
            file_name="outside.mp4",
            file_path=str(outside_media),
            file_hash="outside-hash",
            status="completed",
            result_json={"status": "completed"},
            created_at=old_date,
            updated_at=old_date,
        )
        session.add(analysis)
        session.flush()
        session.add(Job(analysis_id=analysis.id, status="completed", attempts=1))
        session.commit()

        assert cleanup_expired_uploads(session) == 0
        session.refresh(analysis)
        assert analysis.file_path == str(outside_media)
        assert outside_media.is_file()


@pytest.mark.integration
def test_upload_retention_skips_symbolic_links(api_context, monkeypatch, tmp_path):
    _, session_factory, storage_dir = api_context
    monkeypatch.setattr(settings, "upload_retention_days", 30)
    target = tmp_path / "target.mp4"
    target.write_bytes(b"target")
    link = storage_dir / "link.mp4"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("Symlinks are not available in this test environment")
    old_date = datetime.utcnow() - timedelta(days=31)

    with session_factory() as session:
        user = User(email=f"symlink-{uuid4().hex}@example.com", password_hash="hash")
        session.add(user)
        session.flush()
        analysis = Analysis(
            user_id=user.id,
            title="Symlink",
            file_name="link.mp4",
            file_path=str(link),
            file_hash="link-hash",
            status="completed",
            created_at=old_date,
            updated_at=old_date,
        )
        session.add(analysis)
        session.flush()
        session.add(Job(analysis_id=analysis.id, status="completed", attempts=1))
        session.commit()

        assert cleanup_expired_uploads(session) == 0
        assert link.is_symlink()
        assert target.is_file()


@pytest.mark.integration
def test_upload_retention_handles_missing_files(api_context, monkeypatch):
    _, session_factory, storage_dir = api_context
    monkeypatch.setattr(settings, "upload_retention_days", 30)
    missing_media = storage_dir / "missing.mp4"
    old_date = datetime.utcnow() - timedelta(days=31)

    with session_factory() as session:
        user = User(email=f"missing-{uuid4().hex}@example.com", password_hash="hash")
        session.add(user)
        session.flush()
        analysis = Analysis(
            user_id=user.id,
            title="Missing",
            file_name="missing.mp4",
            file_path=str(missing_media),
            file_hash="missing-hash",
            status="failed",
            created_at=old_date,
            updated_at=old_date,
        )
        session.add(analysis)
        session.flush()
        session.add(Job(analysis_id=analysis.id, status="failed", attempts=1))
        session.commit()

        assert cleanup_expired_uploads(session) == 1
        session.refresh(analysis)
        assert analysis.file_path == ""
        assert not missing_media.exists()


@pytest.mark.integration
def test_upload_retention_skips_shared_file(api_context, monkeypatch):
    _, session_factory, storage_dir = api_context
    monkeypatch.setattr(settings, "upload_retention_days", 30)
    shared_media = storage_dir / "shared.mp4"
    shared_media.write_bytes(b"shared")
    old_date = datetime.utcnow() - timedelta(days=31)

    with session_factory() as session:
        user = User(email=f"shared-{uuid4().hex}@example.com", password_hash="hash")
        session.add(user)
        session.flush()
        first = Analysis(
            user_id=user.id,
            title="First",
            file_name="shared.mp4",
            file_path=str(shared_media),
            file_hash="shared-hash",
            status="completed",
            created_at=old_date,
            updated_at=old_date,
        )
        second = Analysis(
            user_id=user.id,
            title="Second",
            file_name="shared.mp4",
            file_path=str(shared_media),
            file_hash="shared-hash",
            status="completed",
            created_at=old_date,
            updated_at=old_date,
        )
        session.add_all([first, second])
        session.flush()
        session.add_all(
            [
                Job(analysis_id=first.id, status="completed", attempts=1),
                Job(analysis_id=second.id, status="completed", attempts=1),
            ]
        )
        session.commit()

        assert cleanup_expired_uploads(session) == 0
        session.refresh(first)
        session.refresh(second)
        assert first.file_path == str(shared_media)
        assert second.file_path == str(shared_media)
        assert shared_media.is_file()


@pytest.mark.integration
def test_upload_retention_commit_failure_restores_file(api_context, monkeypatch):
    _, session_factory, storage_dir = api_context
    monkeypatch.setattr(settings, "upload_retention_days", 30)
    media = storage_dir / "commit-failure.mp4"
    media.write_bytes(b"commit failure")
    old_date = datetime.utcnow() - timedelta(days=31)

    with session_factory() as session:
        user = User(email=f"commit-{uuid4().hex}@example.com", password_hash="hash")
        session.add(user)
        session.flush()
        analysis = Analysis(
            user_id=user.id,
            title="Commit failure",
            file_name="commit-failure.mp4",
            file_path=str(media),
            file_hash="commit-hash",
            status="completed",
            created_at=old_date,
            updated_at=old_date,
        )
        session.add(analysis)
        session.flush()
        session.add(Job(analysis_id=analysis.id, status="completed", attempts=1))
        session.commit()

        def fail_commit():
            raise RuntimeError("synthetic retention commit failure")

        monkeypatch.setattr(session, "commit", fail_commit)
        with pytest.raises(RuntimeError, match="retention commit failure"):
            cleanup_expired_uploads(session)

        session.expire_all()
        session.refresh(analysis)
        assert analysis.file_path == str(media)
        assert media.is_file()
        assert not any(storage_dir.glob(".retention-*.tmp"))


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
