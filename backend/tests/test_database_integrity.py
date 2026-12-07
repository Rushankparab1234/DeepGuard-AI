from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

import app.database as database
from app.api.routers.analyses import delete_analysis
from app.models import Analysis, Job, User


@pytest.fixture
def isolated_database(tmp_path):
    database_path = tmp_path / "integrity.db"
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


def _add_user(session, email="user@example.test"):
    user = User(email=email, password_hash="synthetic-test-hash")
    session.add(user)
    session.flush()
    return user


def _add_analysis(session, user, title="Synthetic analysis"):
    analysis = Analysis(
        user_id=user.id,
        title=title,
        file_name="synthetic.mp4",
        file_path="synthetic://no-file",
        file_hash="synthetic-hash",
        status="queued",
    )
    session.add(analysis)
    session.flush()
    return analysis


def test_sqlite_foreign_keys_enabled_on_independent_connections(isolated_database):
    engine, _ = isolated_database

    with engine.connect() as first, engine.connect() as second:
        assert first.connection.driver_connection is not second.connection.driver_connection
        assert first.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
        assert second.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1


def test_valid_user_analysis_job_references_are_accepted(isolated_database):
    _, session_factory = isolated_database

    with session_factory() as session:
        user = _add_user(session)
        analysis = _add_analysis(session, user)
        job = Job(analysis_id=analysis.id, status="queued", attempts=0)
        session.add(job)
        session.commit()

        assert user.analyses[0].id == analysis.id
        assert job.analysis_id == analysis.id


def test_invalid_analysis_user_reference_is_rejected(isolated_database):
    _, session_factory = isolated_database

    with session_factory() as session:
        session.add(
            Analysis(
                user_id=9999,
                title="Orphan analysis",
                file_name="synthetic.mp4",
                file_path="synthetic://no-file",
                file_hash="synthetic-hash",
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()
        assert session.query(Analysis).count() == 0


def test_invalid_job_analysis_reference_is_rejected(isolated_database):
    _, session_factory = isolated_database

    with session_factory() as session:
        session.add(Job(analysis_id=9999, status="queued", attempts=0))
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()
        assert session.query(Job).count() == 0


def test_existing_user_and_analysis_operations_work(isolated_database):
    _, session_factory = isolated_database

    with session_factory() as session:
        user = _add_user(session)
        analysis = _add_analysis(session, user)
        analysis_id = analysis.id
        user_id = user.id
        session.commit()

        loaded_user = session.query(User).filter(User.id == user_id).one()
        assert loaded_user.analyses[0].id == analysis_id
        loaded_user.analyses[0].title = "Updated synthetic analysis"
        session.commit()

        loaded_analysis = session.query(Analysis).filter(Analysis.id == analysis_id).one()
        assert loaded_analysis.title == "Updated synthetic analysis"


@pytest.mark.parametrize("job_status", ["completed", "failed"])
def test_delete_analysis_with_terminal_job_removes_both(isolated_database, job_status):
    _, session_factory = isolated_database

    with session_factory() as session:
        user = _add_user(session)
        analysis = _add_analysis(session, user)
        job = Job(analysis_id=analysis.id, status=job_status, attempts=1)
        session.add(job)
        session.commit()
        analysis_id, job_id = analysis.id, job.id

        assert delete_analysis(analysis_id, session, user) is None
        assert session.query(Analysis).filter(Analysis.id == analysis_id).count() == 0
        assert session.query(Job).filter(Job.id == job_id).count() == 0


@pytest.mark.parametrize(
    "job_status",
    ["queued", "pending", "validating", "processing", "aggregating"],
)
def test_delete_analysis_with_nonterminal_job_returns_conflict_and_preserves_rows(
    isolated_database, job_status
):
    _, session_factory = isolated_database

    with session_factory() as session:
        user = _add_user(session)
        analysis = _add_analysis(session, user)
        job = Job(analysis_id=analysis.id, status=job_status, attempts=0)
        session.add(job)
        session.commit()
        analysis_id, job_id = analysis.id, job.id

        with pytest.raises(HTTPException) as error:
            delete_analysis(analysis_id, session, user)

        assert error.value.status_code == 409
        assert session.query(Analysis).filter(Analysis.id == analysis_id).count() == 1
        assert session.query(Job).filter(Job.id == job_id).count() == 1


def test_delete_analysis_with_unknown_job_state_returns_conflict(isolated_database):
    _, session_factory = isolated_database

    with session_factory() as session:
        user = _add_user(session)
        analysis = _add_analysis(session, user)
        job = Job(analysis_id=analysis.id, status="unexpected", attempts=0)
        session.add(job)
        session.commit()
        analysis_id, job_id = analysis.id, job.id

        with pytest.raises(HTTPException) as error:
            delete_analysis(analysis_id, session, user)

        assert error.value.status_code == 409
        assert session.query(Analysis).filter(Analysis.id == analysis_id).count() == 1
        assert session.query(Job).filter(Job.id == job_id).count() == 1


def test_delete_analysis_without_job_succeeds(isolated_database):
    _, session_factory = isolated_database

    with session_factory() as session:
        user = _add_user(session)
        analysis = _add_analysis(session, user)
        analysis_id = analysis.id
        session.commit()

        assert delete_analysis(analysis_id, session, user) is None
        assert session.query(Analysis).filter(Analysis.id == analysis_id).count() == 0


def test_failed_analysis_deletion_rolls_back_job_and_analysis(isolated_database, monkeypatch):
    _, session_factory = isolated_database

    with session_factory() as session:
        user = _add_user(session)
        analysis = _add_analysis(session, user)
        job = Job(analysis_id=analysis.id, status="completed", attempts=1)
        session.add(job)
        session.commit()
        analysis_id, job_id = analysis.id, job.id

        def fail_commit():
            raise RuntimeError("synthetic commit failure")

        monkeypatch.setattr(session, "commit", fail_commit)
        with pytest.raises(RuntimeError, match="synthetic commit failure"):
            delete_analysis(analysis_id, session, user)

    with session_factory() as session:
        assert session.query(Analysis).filter(Analysis.id == analysis_id).count() == 1
        assert session.query(Job).filter(Job.id == job_id).count() == 1


def test_non_sqlite_engine_does_not_register_sqlite_listener(monkeypatch):
    calls = []
    monkeypatch.setattr(database.event, "listen", lambda *args, **kwargs: calls.append(args))
    non_sqlite_engine = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

    database._register_sqlite_foreign_key_listener(non_sqlite_engine)

    assert calls == []


def test_analysis_job_unique_constraint_rejects_second_job(isolated_database):
    _, session_factory = isolated_database

    with session_factory() as session:
        user = _add_user(session)
        analysis = _add_analysis(session, user)
        session.add(Job(analysis_id=analysis.id, status="queued", attempts=0))
        session.commit()

        session.add(Job(analysis_id=analysis.id, status="queued", attempts=0))
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()
        assert session.query(Job).filter(Job.analysis_id == analysis.id).count() == 1
