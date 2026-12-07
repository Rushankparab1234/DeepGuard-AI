import csv
import hashlib
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pytest

from app.config import settings
from app.database import SessionLocal, initialize_db
from app.main import startup_event
from app.models import Analysis, Job, User
from app.services import analysis_service
from app.services.dataset_preparation import prepare_dataset
from app.services.media_validation import MediaValidationError, validate_video
from app.services.video_preprocessing import (
    PreprocessingResult,
    SampledFrame,
    preprocess_video,
)


def create_video(path: Path, frame_count=12, fps=6, intensity_offset=0):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (48, 48))
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 encoder is unavailable")
    for frame_index in range(frame_count):
        frame = np.full((48, 48, 3), (frame_index * 10 + intensity_offset) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_preprocessing_extracts_deterministic_timestamped_frames(tmp_path):
    video_path = create_video(tmp_path / "source.mp4", frame_count=24, fps=6)
    validated = validate_video(video_path)
    output_dir = tmp_path / "frames"

    result = preprocess_video(
        video_path,
        output_dir,
        validated_video=validated,
        interval_seconds=1,
        max_frames=3,
    )

    assert result.status == "completed"
    assert [frame.timestamp_seconds for frame in result.frames] == [0.0, 1.0, 2.0]
    assert all((output_dir / frame.file_name).is_file() for frame in result.frames)
    assert result.face_detection in {"configured", "not_configured"}


def test_corrupt_video_has_no_usable_frames(tmp_path):
    video_path = tmp_path / "corrupt.mp4"
    video_path.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isom")

    with pytest.raises(MediaValidationError):
        validate_video(video_path)


def test_preprocessing_reports_time_limit_without_frames(tmp_path, monkeypatch):
    from app.services import video_preprocessing

    video_path = create_video(tmp_path / "source.mp4")
    validated = validate_video(video_path)
    ticks = iter([10.0, 12.0])
    monkeypatch.setattr(video_preprocessing.time, "monotonic", lambda: next(ticks))

    with pytest.raises(MediaValidationError) as error:
        preprocess_video(
            video_path,
            tmp_path / "frames",
            validated_video=validated,
            interval_seconds=1,
            max_processing_seconds=1,
        )

    assert error.value.code == "processing_time_limit"


def test_dataset_deduplicates_hashes_and_keeps_source_splits(tmp_path):
    dataset_root = tmp_path / "sources"
    dataset_root.mkdir()
    entries = []
    for label, prefix in [("authentic", "real"), ("manipulated", "fake")]:
        for index in range(3):
            source_video_id = f"{prefix}-{index}"
            offset = index * 30 + (0 if label == "authentic" else 7)
            path = create_video(
                dataset_root / f"{source_video_id}.mp4",
                frame_count=8,
                fps=4,
                intensity_offset=offset,
            )
            entries.append(
                {"path": path.name, "label": label, "source_video_id": source_video_id}
                | {"source_group_id": source_video_id}
            )
    entries.append(entries[0].copy())
    source_manifest = tmp_path / "sources.csv"
    with source_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label", "source_video_id", "source_group_id"])
        writer.writeheader()
        writer.writerows(entries)

    output_dir = tmp_path / "prepared"
    first = prepare_dataset(source_manifest, dataset_root, output_dir, seed=7, interval_seconds=1)
    rows = list(csv.DictReader(first.manifest_path.open(encoding="utf-8")))
    invalid_rows = list(csv.DictReader(first.invalid_path.open(encoding="utf-8")))

    assert first.summary["duplicate_source_hashes"] == 1
    assert any(row["reason"] == "duplicate file hash" for row in invalid_rows)
    assignments = {}
    for row in rows:
        assignments.setdefault(row["source_video_id"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in assignments.values())
    assert set(assignments) == {f"real-{index}" for index in range(1, 3)} | {
        f"fake-{index}" for index in range(3)
    }
    assert all(row["source_group_id"] == row["source_video_id"] for row in rows)


def test_dataset_marks_conflicting_labels_for_same_hash_invalid(tmp_path):
    dataset_root = tmp_path / "sources"
    dataset_root.mkdir()
    video_path = create_video(dataset_root / "same.mp4")
    source_manifest = tmp_path / "sources.csv"
    with source_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label", "source_video_id", "source_group_id"])
        writer.writeheader()
        writer.writerows(
            [
                {
                    "path": video_path.name,
                    "label": "authentic",
                    "source_video_id": "original",
                    "source_group_id": "group-a",
                },
                {
                    "path": video_path.name,
                    "label": "manipulated",
                    "source_video_id": "copy",
                    "source_group_id": "group-a",
                },
            ]
        )

    result = prepare_dataset(source_manifest, dataset_root, tmp_path / "prepared")
    invalid_rows = list(csv.DictReader(result.invalid_path.open(encoding="utf-8")))

    assert result.summary["conflicting_hashes"] == 1
    assert result.summary["samples"] == 0
    assert all(row["reason"] == "duplicate file hash has conflicting labels" for row in invalid_rows)


def test_training_rejects_source_video_split_leakage(tmp_path):
    from app.services.training import train_detector

    dataset_root = tmp_path / "dataset"
    dataset_root.mkdir()
    import PIL.Image

    manifest_path = dataset_root / "manifest.csv"
    rows = []
    for split in ("train", "validation", "test"):
        for label in (0, 1):
            image_path = dataset_root / f"{split}-{label}.png"
            PIL.Image.new("RGB", (16, 16)).save(image_path)
            rows.append(
                {
                    "sample_id": f"{split}-{label}",
                    "relative_path": image_path.name,
                    "label": label,
                    "split": split,
                    "source_video_id": f"shared-{label}",
                    "source_group_id": f"shared-group-{label}",
                    "source_video_sha256": hashlib.sha256(
                        f"{split}-{label}".encode("utf-8")
                    ).hexdigest(),
                    "frame_index": 0,
                    "timestamp_seconds": 0.0,
                    "preprocessing_config": '{"interval_seconds":1,"max_frames_per_video":1}',
                    "dataset_provenance": "synthetic test fixture only",
                }
            )
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="appears in multiple splits"):
        train_detector(manifest_path, dataset_root, tmp_path / "model.pt")


def _create_job(db, media_path: Path) -> tuple[Analysis, Job]:
    user = User(email=f"pipeline-{uuid4().hex}@example.com", password_hash="test")
    db.add(user)
    db.commit()
    db.refresh(user)
    analysis = Analysis(
        user_id=user.id,
        title="Pipeline fixture",
        file_name=media_path.name,
        file_path=str(media_path),
        file_hash="",
        status="queued",
    )
    db.add(analysis)
    db.commit()
    db.refresh(analysis)
    job = Job(analysis_id=analysis.id, status="queued", message="Awaiting processing", attempts=0)
    db.add(job)
    db.commit()
    db.refresh(job)
    return analysis, job


def test_analysis_job_completes_preprocessing_and_detection(tmp_path, monkeypatch):
    initialize_db()
    storage_dir = tmp_path / "storage"
    storage_dir.mkdir()
    media_path = create_video(storage_dir / "valid.mp4")
    monkeypatch.setattr(settings, "storage_dir", storage_dir)
    monkeypatch.setattr(
        analysis_service,
        "preprocess_video",
        lambda *args, **kwargs: PreprocessingResult(
            status="completed",
            video={"frame_count": 1},
            frames=[
                SampledFrame(
                    frame_index=0,
                    timestamp_seconds=0.0,
                    file_name="frame.jpg",
                    faces=[{"crop_file": "faces/frame_face.jpg"}],
                )
            ],
            errors=[],
            face_detection="configured",
            face_count=1,
            no_face_frames=0,
            crop_count=1,
        ),
    )
    monkeypatch.setattr(
        analysis_service,
        "ensure_model_ready",
        lambda: object(),
    )
    monkeypatch.setattr(
        analysis_service,
        "analyze_preprocessed_video",
        lambda preprocessing, frame_directory, model: {
            "status": "completed",
            "model_version": "test-injected-model",
            "frame_count": len(preprocessing.frames),
            "aggregates": {"mean": 0.5},
        },
    )

    with SessionLocal() as db:
        analysis, job = _create_job(db, media_path)
        analysis_service.process_analysis_job(job.id, db)
        db.refresh(analysis)
        db.refresh(job)

        assert job.status == "completed"
        assert analysis.status == "completed"
        assert analysis.result_json["preprocessing_status"] == "completed"
        assert analysis.result_json["detection_status"] == "completed"
        assert analysis.result_json["preprocessing"]["frame_count"] > 0
    assert not list((storage_dir / ".temporary").iterdir())


def test_missing_detector_fails_explicitly_after_preprocessing(tmp_path, monkeypatch):
    initialize_db()
    storage_dir = tmp_path / "storage"
    storage_dir.mkdir()
    media_path = create_video(storage_dir / "valid.mp4")
    monkeypatch.setattr(settings, "storage_dir", storage_dir)
    monkeypatch.setattr(settings, "model_path", tmp_path / "missing-model.pt")
    monkeypatch.setattr(
        analysis_service,
        "preprocess_video",
        lambda *args, **kwargs: PreprocessingResult(
            status="completed",
            video={"frame_count": 1},
            frames=[
                SampledFrame(
                    frame_index=0,
                    timestamp_seconds=0.0,
                    file_name="frame.jpg",
                    faces=[{"crop_file": "faces/frame_face.jpg"}],
                )
            ],
            errors=[],
            face_detection="configured",
            face_count=1,
            no_face_frames=0,
            crop_count=1,
        ),
    )

    with SessionLocal() as db:
        analysis, job = _create_job(db, media_path)
        analysis_service.process_analysis_job(job.id, db)
        db.refresh(analysis)
        db.refresh(job)

        assert job.status == "failed"
        assert analysis.status == "model_unavailable"
        assert analysis.result_json["preprocessing_status"] == "completed"
        assert analysis.result_json["detection_status"] == "unavailable"
        assert "No trained detector" in analysis.result_json["failure_reason"]
    assert not list((storage_dir / ".temporary").iterdir())


def test_failed_analysis_cleans_temporary_frames(tmp_path, monkeypatch):
    initialize_db()
    storage_dir = tmp_path / "storage"
    storage_dir.mkdir()
    corrupt_path = storage_dir / "corrupt.mp4"
    corrupt_path.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isom")
    monkeypatch.setattr(settings, "storage_dir", storage_dir)

    with SessionLocal() as db:
        analysis, job = _create_job(db, corrupt_path)
        analysis_service.process_analysis_job(job.id, db)
        db.refresh(analysis)
        db.refresh(job)

        assert job.status == "failed"
        assert analysis.status == "failed"
        assert analysis.result_json["validation_status"] == "failed"
    assert not (storage_dir / ".temporary").exists()


def test_startup_requeues_interrupted_job_and_cleans_stale_intermediates(tmp_path, monkeypatch):
        initialize_db()
        storage_dir = tmp_path / "storage"
        temporary_dir = storage_dir / ".temporary" / "abandoned-analysis"
        temporary_dir.mkdir(parents=True)
        (temporary_dir / "frame.jpg").write_bytes(b"temporary")
        media_path = create_video(storage_dir / "valid.mp4")
        monkeypatch.setattr(settings, "storage_dir", storage_dir)

        with SessionLocal() as db:
            analysis, job = _create_job(db, media_path)
            job.status = "processing"
            job.attempts = 1
            analysis.status = "processing"
            db.commit()
            job_id = job.id

        startup_event()

        with SessionLocal() as db:
            recovered_job = db.query(Job).filter(Job.id == job_id).one()
            recovered_analysis = db.query(Analysis).filter(Analysis.id == recovered_job.analysis_id).one()
            assert recovered_job.status == "queued"
            assert recovered_analysis.status == "queued"
        assert list((storage_dir / ".temporary").iterdir()) == []
