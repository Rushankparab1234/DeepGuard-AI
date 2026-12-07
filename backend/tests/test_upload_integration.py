import hashlib
import io
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from starlette.datastructures import UploadFile

import app.database as database
from app.config import settings
from app.models import Analysis, Job, User
from app.services.analysis_service import _save_upload, create_analysis_record
from app.services.media_validation import MediaValidationError, validate_video


@pytest.fixture
def isolated_database(tmp_path):
    database_path = tmp_path / "upload-integration.db"
    engine = create_engine(
        f"sqlite:///{database_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    database._register_sqlite_foreign_key_listener(engine)
    database.Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    try:
        yield engine, session_factory
    finally:
        engine.dispose()


@pytest.fixture
def isolated_storage(tmp_path, monkeypatch):
    storage_dir = tmp_path / "private-storage"
    storage_dir.mkdir()
    monkeypatch.setattr(settings, "storage_dir", storage_dir)
    monkeypatch.setattr(settings, "max_upload_mb", 250)
    yield storage_dir


@pytest.fixture
def synthetic_mp4(tmp_path):
    video_path = tmp_path / "synthetic.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (64, 64),
    )
    if not writer.isOpened():
        pytest.fail("Codec limitation: OpenCV could not open the MP4V VideoWriter")

    for frame_index in range(10):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame[:] = (frame_index * 10, 100, 150)
        cv2.circle(frame, (30 + frame_index, 30), 10, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()

    if not video_path.is_file() or video_path.stat().st_size == 0:
        pytest.fail("Codec limitation: synthetic MP4 fixture was not written")

    metadata = validate_video(video_path)
    if metadata.frame_count <= 0:
        pytest.fail("Codec limitation: synthetic MP4 fixture had no decodable frames")
    return video_path


def _upload(filename: str, contents: bytes) -> UploadFile:
    return UploadFile(filename=filename, file=io.BytesIO(contents))


def _create_user(session, email="upload-user@example.test"):
    user = User(email=email, password_hash="synthetic-test-hash")
    session.add(user)
    session.flush()
    return user


def _assert_no_records(session_factory):
    with session_factory() as session:
        assert session.query(Analysis).count() == 0
        assert session.query(Job).count() == 0


def _add_discovery_user_analysis_job(
    session,
    *,
    status="queued",
    created_at=None,
):
    user = _create_user(
        session,
        email=f"discovery-{uuid4().hex}@example.test",
    )
    analysis = Analysis(
        user_id=user.id,
        title="Discovery fixture",
        file_name="discovery.mp4",
        file_path="tmp://discovery.mp4",
        file_hash="discovery-hash",
        status=status,
        created_at=created_at,
        updated_at=created_at,
    )
    session.add(analysis)
    session.flush()
    job = Job(
        analysis_id=analysis.id,
        status=status,
        message="Discovery fixture",
        attempts=0,
        created_at=created_at,
        updated_at=created_at,
    )
    session.add(job)
    session.flush()
    return analysis, job


@pytest.mark.asyncio
async def test_valid_upload_creates_associated_analysis_and_job(
    isolated_database,
    isolated_storage,
    synthetic_mp4,
):
    _, session_factory = isolated_database
    original_bytes = synthetic_mp4.read_bytes()
    analysis_id = None
    job_id = None

    with session_factory() as session:
        user = _create_user(session)
        session.commit()
        upload = _upload("synthetic.mp4", original_bytes)

        analysis = await create_analysis_record(
            session,
            user,
            "Synthetic upload",
            upload,
        )
        session.refresh(analysis)

        job = session.query(Job).filter(Job.analysis_id == analysis.id).one()
        stored_path = Path(analysis.file_path)

        assert analysis.status == "queued"
        assert job.status == "queued"
        assert job.attempts == 0
        assert analysis.user_id == user.id
        assert job.analysis_id == analysis.id
        assert stored_path.parent == isolated_storage.resolve()
        assert stored_path.exists()
        assert stored_path.read_bytes() == original_bytes
        assert stored_path.name != "synthetic.mp4"
        assert len(stored_path.stem) == 32
        assert stored_path.suffix == ".mp4"
        assert analysis.file_name == "synthetic.mp4"
        assert analysis.file_hash == hashlib.sha256(original_bytes).hexdigest()
        analysis_id = analysis.id
        job_id = job.id

    with session_factory() as session:
        persisted_analysis = session.query(Analysis).filter(Analysis.id == analysis_id).one()
        persisted_job = session.query(Job).filter(Job.id == job_id).one()
        persisted_path = Path(persisted_analysis.file_path)

        assert persisted_analysis.status == "queued"
        assert persisted_job.status == "queued"
        assert persisted_job.analysis_id == persisted_analysis.id
        assert persisted_path.read_bytes() == original_bytes
        assert persisted_analysis.file_hash == hashlib.sha256(original_bytes).hexdigest()


@pytest.mark.asyncio
async def test_valid_upload_router_persists_analysis_and_job_without_queue(
    isolated_database,
    isolated_storage,
    synthetic_mp4,
):
    from app.api.routers.analyses import create_analysis

    _, session_factory = isolated_database

    with session_factory() as session:
        user = _create_user(session)
        session.commit()
        analysis = await create_analysis(
            title="Queue test",
            file=_upload("synthetic.mp4", synthetic_mp4.read_bytes()),
            db=session,
            current_user=user,
        )
        job = session.query(Job).filter(Job.analysis_id == analysis.id).one()

        assert session.query(Analysis).filter(Analysis.id == analysis.id).count() == 1
        assert job.status == "queued"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "contents", "expected_code"),
    [
        ("file.txt", b"plain text", "unsupported_extension"),
        (
            "mismatch.avi",
            b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42",
            "extension_signature_mismatch",
        ),
        ("invalid.mp4", b"not a video", "unsupported_signature"),
    ],
)
async def test_save_upload_rejects_invalid_names_or_signatures(
    isolated_database,
    isolated_storage,
    filename,
    contents,
    expected_code,
):
    _, session_factory = isolated_database

    with pytest.raises(MediaValidationError) as error:
        await _save_upload(_upload(filename, contents))

    assert error.value.code == expected_code
    assert list(isolated_storage.iterdir()) == []
    _assert_no_records(session_factory)


@pytest.mark.asyncio
async def test_empty_upload_is_rejected_and_cleaned(
    isolated_database,
    isolated_storage,
):
    _, session_factory = isolated_database

    with pytest.raises(MediaValidationError) as error:
        await _save_upload(_upload("empty.mp4", b""))

    assert error.value.code == "empty_file"
    assert list(isolated_storage.iterdir()) == []
    _assert_no_records(session_factory)


@pytest.mark.asyncio
async def test_oversized_upload_is_rejected_and_cleaned(
    isolated_database,
    isolated_storage,
    monkeypatch,
):
    _, session_factory = isolated_database
    monkeypatch.setattr(settings, "max_upload_mb", 0)

    with pytest.raises(MediaValidationError) as error:
        await _save_upload(_upload("large.mp4", b"too large"))

    assert error.value.code == "file_too_large"
    assert list(isolated_storage.iterdir()) == []
    _assert_no_records(session_factory)


def test_full_validation_accepts_decodable_synthetic_video(synthetic_mp4):
    metadata = validate_video(synthetic_mp4)

    assert metadata.container == "mp4"
    assert metadata.frame_count == 10
    assert metadata.width == 64
    assert metadata.height == 64
    assert metadata.duration_seconds == pytest.approx(1.0)
    assert len(metadata.sha256) == 64


def test_full_validation_rejects_corrupt_truncated_video(tmp_path):
    corrupt_path = tmp_path / "corrupt.mp4"
    corrupt_path.write_bytes(
        b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isom"
    )

    with pytest.raises(MediaValidationError) as error:
        validate_video(corrupt_path)

    assert error.value.code == "decode_failed"


@pytest.mark.asyncio
async def test_upload_write_failure_removes_partial_file(
    isolated_database,
    isolated_storage,
):
    _, session_factory = isolated_database

    class FailingUpload(UploadFile):
        def __init__(self, filename, file):
            super().__init__(filename=filename, file=file)
            self._read_count = 0

        async def read(self, size=-1):
            self._read_count += 1
            if self._read_count == 1:
                return b"partial-video-data"
            raise OSError("synthetic write failure")

    failing_upload = FailingUpload(filename="failure.mp4", file=io.BytesIO(b"unused"))

    with pytest.raises(OSError, match="synthetic write failure"):
        await _save_upload(failing_upload)

    assert list(isolated_storage.iterdir()) == []
    _assert_no_records(session_factory)


@pytest.mark.asyncio
async def test_first_analysis_commit_failure_removes_upload_and_records(
    isolated_database,
    isolated_storage,
    synthetic_mp4,
):
    _, session_factory = isolated_database

    with session_factory() as session:
        user = _create_user(session)
        session.commit()

        def fail_commit():
            raise RuntimeError("synthetic first commit failure")

        original_commit = session.commit
        session.commit = fail_commit
        try:
            with pytest.raises(RuntimeError, match="synthetic first commit failure"):
                await create_analysis_record(
                    session,
                    user,
                    "First commit failure",
                    _upload("synthetic.mp4", synthetic_mp4.read_bytes()),
                )
        finally:
            session.commit = original_commit

    assert list(isolated_storage.iterdir()) == []
    _assert_no_records(session_factory)


@pytest.mark.asyncio
async def test_analysis_flush_failure_removes_upload_and_records(
    isolated_database,
    isolated_storage,
    synthetic_mp4,
):
    _, session_factory = isolated_database

    with session_factory() as session:
        user = _create_user(session)
        session.commit()

        original_flush = session.flush

        def fail_flush(*args, **kwargs):
            raise RuntimeError("synthetic Analysis flush failure")

        session.flush = fail_flush
        try:
            with pytest.raises(RuntimeError, match="synthetic Analysis flush failure"):
                await create_analysis_record(
                    session,
                    user,
                    "Analysis flush failure",
                    _upload("synthetic.mp4", synthetic_mp4.read_bytes()),
                )
        finally:
            session.flush = original_flush

    assert list(isolated_storage.iterdir()) == []
    _assert_no_records(session_factory)


@pytest.mark.asyncio
async def test_job_flush_failure_removes_upload_and_records(
    isolated_database,
    isolated_storage,
    synthetic_mp4,
):
    _, session_factory = isolated_database

    with session_factory() as session:
        user = _create_user(session)
        session.commit()

        original_flush = session.flush
        flush_count = 0

        def fail_second_flush(*args, **kwargs):
            nonlocal flush_count
            flush_count += 1
            if flush_count == 2:
                raise RuntimeError("synthetic Job flush failure")
            return original_flush(*args, **kwargs)

        session.flush = fail_second_flush
        try:
            with pytest.raises(RuntimeError, match="synthetic Job flush failure"):
                await create_analysis_record(
                    session,
                    user,
                    "Job flush failure",
                    _upload("synthetic.mp4", synthetic_mp4.read_bytes()),
                )
        finally:
            session.flush = original_flush

    assert list(isolated_storage.iterdir()) == []
    _assert_no_records(session_factory)


@pytest.mark.asyncio
async def test_final_commit_failure_removes_analysis_job_and_upload(
    isolated_database,
    isolated_storage,
    synthetic_mp4,
):
    _, session_factory = isolated_database

    with session_factory() as session:
        user = _create_user(session)
        session.commit()

        original_commit = session.commit

        def fail_commit():
            raise RuntimeError("synthetic final commit failure")

        session.commit = fail_commit
        try:
            with pytest.raises(RuntimeError, match="synthetic final commit failure"):
                await create_analysis_record(
                    session,
                    user,
                    "Final commit failure",
                    _upload("synthetic.mp4", synthetic_mp4.read_bytes()),
                )
        finally:
            session.commit = original_commit

    assert list(isolated_storage.iterdir()) == []
    _assert_no_records(session_factory)


def test_discovery_finds_committed_queued_job(
    isolated_database,
    monkeypatch,
):
    from app import main

    engine, session_factory = isolated_database
    monkeypatch.setattr(main, "SessionLocal", session_factory)

    with session_factory() as session:
        _, job = _add_discovery_user_analysis_job(session, status="queued")
        session.commit()
        job_id = job.id

    with session_factory() as independent_session:
        independent_job = independent_session.query(Job).filter(Job.id == job_id).one()
        assert independent_job.status == "queued"

    assert main.discover_next_pending_job_id() == job_id


def test_discovery_finds_pending_job(
    isolated_database,
    monkeypatch,
):
    from app import main

    _, session_factory = isolated_database
    monkeypatch.setattr(main, "SessionLocal", session_factory)

    with session_factory() as session:
        _, job = _add_discovery_user_analysis_job(session, status="pending")
        session.commit()
        job_id = job.id

    assert main.discover_next_pending_job_id() == job_id


def test_discovery_uses_deterministic_created_at_then_id_order(
    isolated_database,
    monkeypatch,
):
    from app import main

    _, session_factory = isolated_database
    monkeypatch.setattr(main, "SessionLocal", session_factory)
    base_time = datetime(2025, 1, 1, 12, 0, 0)

    with session_factory() as session:
        _, newer_job = _add_discovery_user_analysis_job(
            session,
            status="queued",
            created_at=base_time + timedelta(seconds=10),
        )
        session.flush()

        older_user = _create_user(
            session,
            email=f"older-discovery-{uuid4().hex}@example.test",
        )
        older_analysis = Analysis(
            user_id=older_user.id,
            title="Older discovery fixture",
            file_name="older.mp4",
            file_path="tmp://older.mp4",
            file_hash="older-hash",
            status="pending",
            created_at=base_time,
            updated_at=base_time,
        )
        session.add(older_analysis)
        session.flush()
        older_job = Job(
            analysis_id=older_analysis.id,
            status="pending",
            message="Older discovery fixture",
            attempts=0,
            created_at=base_time,
            updated_at=base_time,
        )
        session.add(older_job)
        session.flush()

        session.commit()
        older_job_id = older_job.id
        newer_job_id = newer_job.id

    assert newer_job_id != older_job_id
    assert main.discover_next_pending_job_id() == older_job_id


def test_discovery_excludes_completed_and_failed_jobs(
    isolated_database,
    monkeypatch,
):
    from app import main

    _, session_factory = isolated_database
    monkeypatch.setattr(main, "SessionLocal", session_factory)

    with session_factory() as session:
        _, completed_job = _add_discovery_user_analysis_job(
            session,
            status="completed",
        )
        _, failed_job = _add_discovery_user_analysis_job(
            session,
            status="failed",
        )
        session.commit()

        _, queued_job = _add_discovery_user_analysis_job(
            session,
            status="queued",
        )
        session.commit()
        queued_job_id = queued_job.id
        completed_job_id = completed_job.id
        failed_job_id = failed_job.id

    with session_factory() as independent_session:
        statuses = {
            job.status
            for job in independent_session.query(Job).all()
        }
        assert statuses == {"completed", "failed", "queued"}
        assert independent_session.query(Job).filter(Job.id == completed_job_id).count() == 1
        assert independent_session.query(Job).filter(Job.id == failed_job_id).count() == 1

    assert main.discover_next_pending_job_id() == queued_job_id


def test_discovery_returns_none_when_queue_is_empty(
    isolated_database,
    monkeypatch,
):
    from app import main

    _, session_factory = isolated_database
    monkeypatch.setattr(main, "SessionLocal", session_factory)

    with session_factory() as session:
        _, completed_job = _add_discovery_user_analysis_job(
            session,
            status="completed",
        )
        _, failed_job = _add_discovery_user_analysis_job(
            session,
            status="failed",
        )
        session.commit()

    assert main.discover_next_pending_job_id() is None


def test_discovery_survives_database_engine_disposal_and_recreation(
    isolated_database,
    monkeypatch,
):
    from app import main

    engine, session_factory = isolated_database
    database_path = Path(engine.url.database)
    monkeypatch.setattr(main, "SessionLocal", session_factory)

    with session_factory() as session:
        _, job = _add_discovery_user_analysis_job(session, status="queued")
        session.commit()
        job_id = job.id

    engine.dispose()
    recreated_engine = create_engine(
        f"sqlite:///{database_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    database._register_sqlite_foreign_key_listener(recreated_engine)
    recreated_session_factory = sessionmaker(
        bind=recreated_engine,
        autoflush=False,
        autocommit=False,
    )

    try:
        monkeypatch.setattr(main, "SessionLocal", recreated_session_factory)

        with recreated_session_factory() as independent_session:
            persisted_job = independent_session.query(Job).filter(Job.id == job_id).one()
            assert persisted_job.status == "queued"

        assert main.discover_next_pending_job_id() == job_id
    finally:
        recreated_engine.dispose()
