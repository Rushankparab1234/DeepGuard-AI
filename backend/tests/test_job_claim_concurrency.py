from datetime import datetime, timedelta
from uuid import uuid4

from app.database import SessionLocal, initialize_db
from app.models import Analysis, Job, User
from app.services.analysis_service import claim_job, heartbeat_job, recover_expired_jobs, validate_claim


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
