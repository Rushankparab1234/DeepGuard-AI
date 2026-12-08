from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from threading import Barrier
from uuid import uuid4

from sqlalchemy import event

import app.database as database
from app.database import SessionLocal, initialize_db
from app.models import Analysis, Job, User
from app.services.analysis_service import (
    _update_status,
    claim_job,
    heartbeat_job,
    recover_expired_jobs,
    validate_claim,
)


def _create_job():
    initialize_db()
    with SessionLocal() as db:
        user = User(email=f"claim-{uuid4().hex}@example.test", password_hash="test")
        db.add(user)
        db.flush()
        analysis = Analysis(
            user_id=user.id,
            title="Claim fixture",
            file_name="fixture.mp4",
            file_path="tmp://fixture.mp4",
            file_hash="fixture",
            status="queued",
        )
        db.add(analysis)
        db.flush()
        job = Job(analysis_id=analysis.id, status="queued", attempts=0)
        db.add(job)
        db.commit()
        return job.id


def test_two_claim_attempts_only_one_succeed():
    job_id = _create_job()
    with SessionLocal() as first:
        first_claim = claim_job(first, job_id, "worker-a")
    with SessionLocal() as second:
        second_claim = claim_job(second, job_id, "worker-b")
    assert first_claim is not None
    assert second_claim is None


def test_worker_heartbeat_and_stale_fencing():
    job_id = _create_job()
    with SessionLocal() as db:
        claim = claim_job(db, job_id, "worker-a")
        assert claim is not None
        assert heartbeat_job(db, job_id, "worker-a", claim["generation"])
        assert not heartbeat_job(db, job_id, "worker-b", claim["generation"])


def test_expired_lease_recovery_requeues_job():
    job_id = _create_job()
    with SessionLocal() as db:
        claim = claim_job(db, job_id, "worker-a")
        assert claim is not None
        job = db.query(Job).filter(Job.id == job_id).one()
        job.lease_expires_at = datetime.utcnow() - timedelta(seconds=1)
        db.commit()
        assert recover_expired_jobs(db, max_attempts=3) == 1
        db.refresh(job)
        assert job.status == "queued"
        assert job.worker_owner is None


def test_concurrent_recovery_of_expired_job_is_applied_once():
    job_id = _create_job()
    with SessionLocal() as db:
        claim = claim_job(db, job_id, "expired-worker")
        assert claim is not None
        job = db.query(Job).filter(Job.id == job_id).one()
        analysis = db.query(Analysis).filter(Analysis.id == job.analysis_id).one()
        job.status = "processing"
        job.lease_expires_at = datetime.utcnow() - timedelta(seconds=1)
        analysis.status = "processing"
        db.commit()
        initial_attempts = job.attempts
        initial_generation = job.claim_generation

    both_recovery_reads_completed = Barrier(2)

    def synchronize_recovery_reads(
        _connection,
        _cursor,
        statement,
        _parameters,
        _context,
        _executemany,
    ):
        normalized_statement = statement.lower()
        if (
            normalized_statement.lstrip().startswith("select")
            and "from jobs" in normalized_statement
            and "analysis_id" in normalized_statement
            and "claim_generation" in normalized_statement
        ):
            both_recovery_reads_completed.wait(timeout=10)

    event.listen(database.engine, "after_cursor_execute", synchronize_recovery_reads)
    try:
        def recover_in_independent_session():
            with SessionLocal() as session:
                return recover_expired_jobs(session, max_attempts=3)

        with ThreadPoolExecutor(max_workers=2) as workers:
            results = list(workers.map(lambda _worker: recover_in_independent_session(), range(2)))
    finally:
        event.remove(database.engine, "after_cursor_execute", synchronize_recovery_reads)

    assert sorted(results) == [0, 1]
    with SessionLocal() as db:
        job = db.query(Job).filter(Job.id == job_id).one()
        analysis = db.query(Analysis).filter(Analysis.id == job.analysis_id).one()

        assert job.status == "queued"
        assert job.worker_owner is None
        assert analysis.status == "queued"
        assert job.attempts == initial_attempts
        assert job.claim_generation == initial_generation
        assert recover_expired_jobs(db, max_attempts=3) == 0

        next_claim = claim_job(db, job_id, "next-worker")
        assert next_claim == {
            "owner": "next-worker",
            "generation": initial_generation + 1,
        }
        db.refresh(job)
        assert job.attempts == initial_attempts + 1
        assert job.claim_generation == initial_generation + 1


def test_fencing_token_rejects_stale_worker():
    job_id = _create_job()
    with SessionLocal() as db:
        claim = claim_job(db, job_id, "worker-a")
        assert claim is not None
        assert validate_claim(db, job_id, "worker-a", claim["generation"]) is not None
        assert validate_claim(db, job_id, "worker-a", claim["generation"] - 1) is None
        assert validate_claim(db, job_id, "worker-b", claim["generation"]) is None


def test_retry_exhaustion_moves_job_to_failed():
    job_id = _create_job()
    with SessionLocal() as db:
        job = db.query(Job).filter(Job.id == job_id).one()
        job.attempts = 2
        job.status = "processing"
        job.worker_owner = "worker-a"
        job.claim_generation = 1
        job.lease_expires_at = datetime.utcnow() - timedelta(seconds=1)
        db.commit()
        assert recover_expired_jobs(db, max_attempts=2) == 1
        db.refresh(job)
        assert job.status == "failed"


def test_stale_worker_cannot_update_analysis_after_job_is_reclaimed():
    job_id = _create_job()
    stale_session = SessionLocal()
    try:
        stale_claim = claim_job(stale_session, job_id, "worker-a")
        assert stale_claim is not None
        stale_job = stale_session.query(Job).filter(Job.id == job_id).one()
        stale_analysis = stale_session.query(Analysis).filter(
            Analysis.id == stale_job.analysis_id
        ).one()

        with SessionLocal() as current_session:
            assert recover_expired_jobs(current_session) == 0
            current_job = current_session.query(Job).filter(Job.id == job_id).one()
            current_job.lease_expires_at = datetime.utcnow() - timedelta(seconds=1)
            current_session.commit()
            assert recover_expired_jobs(current_session) == 1
            current_claim = claim_job(current_session, job_id, "worker-b")
            assert current_claim is not None

        assert not _update_status(
            stale_session,
            stale_analysis,
            stale_job,
            "validating",
            "Stale worker update",
            "worker-a",
            stale_claim["generation"],
        )
    finally:
        stale_session.close()

    with SessionLocal() as db:
        current_job = db.query(Job).filter(Job.id == job_id).one()
        analysis = db.query(Analysis).filter(Analysis.id == current_job.analysis_id).one()
        assert current_job.worker_owner == "worker-b"
        assert current_job.status == "processing"
        assert analysis.status == "queued"
