from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from fastapi.testclient import TestClient

from app.main import app
from app.api.routers import system
from app.config import settings
from app.database import initialize_db
from app.services.ml import ModelUnavailableError


def test_health_endpoint():
    client = TestClient(app)
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    client.close()


def test_readiness_endpoint_checks_database_connection(monkeypatch):
    monkeypatch.setattr(system, "ensure_model_ready", lambda: SimpleNamespace(version="test-model"))

    client = TestClient(app)
    response = client.get("/api/v1/ready")
    client.close()

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert response.json()["database"] == "ok"
    assert response.json()["model"] == "test-model"


def test_readiness_endpoint_reports_database_failure(monkeypatch):
    class FailedDatabaseSession:
        def execute(self, statement):
            raise RuntimeError("database connection unavailable")

        def close(self):
            pass

    monkeypatch.setattr(system, "SessionLocal", FailedDatabaseSession)

    client = TestClient(app)
    response = client.get("/api/v1/ready")
    client.close()

    assert response.status_code == 503
    assert response.json()["detail"] == {
        "status": "not_ready",
        "database": "unavailable",
        "model": "not_checked",
        "message": "Database connection is unavailable.",
    }


def test_readiness_reports_missing_detector_without_faking_predictions(monkeypatch):
    def missing_model():
        raise ModelUnavailableError("No trained detector is installed.")

    monkeypatch.setattr(system, "ensure_model_ready", missing_model)
    client = TestClient(app)
    response = client.get("/api/v1/ready")
    client.close()

    assert response.status_code == 503
    assert response.json()["detail"] == {
        "status": "not_ready",
        "database": "ok",
        "model": "unavailable",
        "detection": "unavailable",
        "message": "A compatible trained model is not available.",
    }


def test_register_and_login_and_analysis(tmp_path, monkeypatch):
    initialize_db()
    client = TestClient(app)
    monkeypatch.setattr(settings, "storage_dir", tmp_path / "private-storage")
    monkeypatch.setattr(app.state, "background_tasks", [], raising=False)

    video_path = tmp_path / "fixture.mp4"
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
    for frame_idx in range(10):
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        image[:] = (frame_idx * 10, 100, 150)
        cv2.circle(image, (30 + frame_idx, 30), 10, (255, 255, 255), -1)
        writer.write(image)
    writer.release()

    email = f"demo-{uuid4().hex}@example.com"
    register = client.post("/api/v1/auth/register", json={"email": email, "password": "StrongPass123"})
    assert register.status_code == 201, register.text
    login = client.post("/api/v1/auth/login", json={"email": email, "password": "StrongPass123"})
    assert login.status_code == 200, login.text
    token = login.json()["access_token"]

    headers = {"Authorization": f"Bearer {token}"}
    with video_path.open("rb") as handle:
        response = client.post(
            "/api/v1/analyses",
            files={"file": (video_path.name, handle.read(), "video/mp4")},
            data={"title": "Synthetic test video"},
            headers=headers,
        )
    assert response.status_code == 201, response.text
    analysis = response.json()
    assert analysis["status"] in {
        "queued",
        "validating",
        "processing",
        "aggregating",
        "completed",
        "failed",
        "model_unavailable",
    }
    rejected = client.post(
        "/api/v1/analyses",
        files={"file": ("not-a-video.mp4", b"untrusted bytes", "video/mp4")},
        data={"title": "Invalid fixture"},
        headers=headers,
    )
    assert rejected.status_code == 415
    client.close()
