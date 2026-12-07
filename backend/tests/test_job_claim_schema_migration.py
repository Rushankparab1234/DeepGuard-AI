import sqlite3
from pathlib import Path

import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker

import app.database as database
from app.models import Analysis, Job, User
from scripts import migrate_job_claim_schema as migration


@pytest.fixture
def legacy_database(tmp_path):
    database_path = tmp_path / "legacy.db"
    connection = sqlite3.connect(database_path)
    try:
        connection.executescript(
            """
            CREATE TABLE users (
                id INTEGER PRIMARY KEY,
                email VARCHAR(255) NOT NULL UNIQUE,
                password_hash VARCHAR(255) NOT NULL,
                created_at DATETIME NOT NULL
            );
            CREATE TABLE analyses (
                id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL,
                title VARCHAR(255) NOT NULL,
                file_name VARCHAR(255) NOT NULL,
                file_path VARCHAR(500) NOT NULL,
                file_hash VARCHAR(128) NOT NULL,
                status VARCHAR(50) NOT NULL,
                result_json JSON,
                created_at DATETIME NOT NULL,
                updated_at DATETIME NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            );
            CREATE TABLE jobs (
                id INTEGER PRIMARY KEY,
                analysis_id INTEGER NOT NULL UNIQUE,
                status VARCHAR(50) NOT NULL,
                message VARCHAR(255),
                attempts INTEGER NOT NULL,
                created_at DATETIME NOT NULL,
                updated_at DATETIME NOT NULL,
                FOREIGN KEY(analysis_id) REFERENCES analyses(id)
            );
            INSERT INTO users (
                id, email, password_hash, created_at
            ) VALUES (
                1, 'legacy@example.test', 'legacy-hash', '2025-01-01 00:00:00'
            );
            INSERT INTO analyses (
                id, user_id, title, file_name, file_path, file_hash,
                status, result_json, created_at, updated_at
            ) VALUES (
                1, 1, 'Existing', 'existing.mp4', 'tmp://existing.mp4',
                'existing-hash', 'processing', NULL,
                '2025-01-01 00:00:00', '2025-01-01 00:05:00'
            );
            INSERT INTO jobs (
                id, analysis_id, status, message, attempts,
                created_at, updated_at
            ) VALUES (
                1, 1, 'processing', 'Existing message', 1,
                '2025-01-01 00:00:00', '2025-01-01 00:05:00'
            );
            """
        )
        connection.commit()
    finally:
        connection.close()
    return database_path


@pytest.fixture
def orm_database(tmp_path):
    database_path = tmp_path / "orm.db"
    engine = create_engine(
        f"sqlite:///{database_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    database._register_sqlite_foreign_key_listener(engine)
    database.Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    try:
        yield engine, Session
    finally:
        engine.dispose()


def test_new_job_receives_claim_generation_zero(orm_database):
    _, Session = orm_database

    with Session() as session:
        user = User(email="schema@example.test", password_hash="test")
        session.add(user)
        session.flush()
        analysis = Analysis(
            user_id=user.id,
            title="Schema fixture",
            file_name="schema.mp4",
            file_path="tmp://schema.mp4",
            file_hash="schema-hash",
            status="queued",
        )
        session.add(analysis)
        session.flush()
        job = Job(
            analysis_id=analysis.id,
            status="queued",
            message="Queued",
            attempts=0,
        )
        session.add(job)
        session.commit()

        assert job.claim_generation == 0


def test_all_new_fields_are_present_in_orm_model(orm_database):
    engine, _ = orm_database
    model_columns = {column.name for column in Job.__table__.columns}

    assert {
        "worker_owner",
        "claimed_at",
        "lease_expires_at",
        "heartbeat_at",
        "claim_generation",
        "available_at",
    }.issubset(model_columns)

    indexes = {
        index["name"]: set(index["column_names"])
        for index in inspect(engine).get_indexes("jobs")
    }
    assert "ix_jobs_status_available_created_id" in indexes
    assert "ix_jobs_status_lease" in indexes


def test_nullable_fields_accept_null(orm_database):
    _, Session = orm_database

    with Session() as session:
        user = User(email="nullable@example.test", password_hash="test")
        session.add(user)
        session.flush()
        analysis = Analysis(
            user_id=user.id,
            title="Nullable fixture",
            file_name="nullable.mp4",
            file_path="tmp://nullable.mp4",
            file_hash="nullable-hash",
            status="queued",
        )
        session.add(analysis)
        session.flush()
        job = Job(
            analysis_id=analysis.id,
            status="queued",
            message="Queued",
            attempts=0,
            worker_owner=None,
            claimed_at=None,
            lease_expires_at=None,
            heartbeat_at=None,
            available_at=None,
        )
        session.add(job)
        session.commit()

        assert job.worker_owner is None
        assert job.claimed_at is None
        assert job.lease_expires_at is None
        assert job.heartbeat_at is None
        assert job.available_at is None


def test_migration_preserves_existing_rows_and_sets_generation(
    legacy_database,
    tmp_path,
):
    backup = tmp_path / "legacy.bak"
    inspection = migration.apply_migration(legacy_database, backup)

    assert inspection.missing_columns == []
    assert backup.is_file()
    assert backup.stat().st_size > 0

    connection = sqlite3.connect(legacy_database)
    try:
        row = connection.execute(
            """
            SELECT
                analysis_id, status, message, attempts,
                created_at, updated_at, claim_generation,
                worker_owner, claimed_at, lease_expires_at,
                heartbeat_at, available_at
            FROM jobs
            WHERE id=1
            """
        ).fetchone()
    finally:
        connection.close()

    assert row == (
        1,
        "processing",
        "Existing message",
        1,
        "2025-01-01 00:00:00",
        "2025-01-01 00:05:00",
        0,
        None,
        None,
        None,
        None,
        None,
    )


def test_migration_creates_expected_indexes(legacy_database, tmp_path):
    backup = tmp_path / "indexes.bak"
    migration.apply_migration(legacy_database, backup)

    connection = sqlite3.connect(legacy_database)
    try:
        index_rows = connection.execute('PRAGMA index_list("jobs")').fetchall()
        index_names = {str(row[1]) for row in index_rows}

        available_columns = [
            str(row[2])
            for row in connection.execute(
                'PRAGMA index_info("ix_jobs_status_available_created_id")'
            )
        ]
        lease_columns = [
            str(row[2])
            for row in connection.execute(
                'PRAGMA index_info("ix_jobs_status_lease")'
            )
        ]
    finally:
        connection.close()

    assert "ix_jobs_status_available_created_id" in index_names
    assert "ix_jobs_status_lease" in index_names
    assert available_columns == [
        "status",
        "available_at",
        "created_at",
        "id",
    ]
    assert lease_columns == ["status", "lease_expires_at"]


def test_inspection_twice_is_safe(legacy_database):
    first = migration.inspect_database(legacy_database)
    second = migration.inspect_database(legacy_database)

    assert first == second
    assert first.jobs_table_present is True
    assert set(first.missing_columns) == set(migration.EXPECTED_COLUMNS)
    assert set(first.missing_indexes) == set(migration.EXPECTED_INDEXES)


def test_applying_migration_twice_is_repeatable(legacy_database, tmp_path):
    first_backup = tmp_path / "first.bak"
    second_backup = tmp_path / "second.bak"

    migration.apply_migration(legacy_database, first_backup)
    inspection = migration.apply_migration(legacy_database, second_backup)

    assert inspection.missing_columns == []
    assert inspection.missing_indexes == []

    connection = sqlite3.connect(legacy_database)
    try:
        column_names = {
            str(row[1])
            for row in connection.execute('PRAGMA table_info("jobs")')
        }
        index_names = {
            str(row[1])
            for row in connection.execute('PRAGMA index_list("jobs")')
        }
    finally:
        connection.close()

    assert set(migration.EXPECTED_COLUMNS).issubset(column_names)
    assert set(migration.EXPECTED_INDEXES).issubset(index_names)


def test_dry_run_does_not_modify_database(legacy_database):
    before = legacy_database.read_bytes()
    inspection = migration.inspect_database(legacy_database)
    after = legacy_database.read_bytes()

    assert before == after
    assert inspection.missing_columns


def test_apply_refuses_to_overwrite_existing_backup(legacy_database, tmp_path):
    backup = tmp_path / "existing.bak"
    backup.write_bytes(b"existing backup")

    with pytest.raises(migration.MigrationError, match="refusing to overwrite"):
        migration.apply_migration(legacy_database, backup)

    connection = sqlite3.connect(legacy_database)
    try:
        columns = {
            str(row[1])
            for row in connection.execute('PRAGMA table_info("jobs")')
        }
    finally:
        connection.close()

    assert "claim_generation" not in columns
    assert backup.read_bytes() == b"existing backup"


def test_migration_failure_reports_without_modifying_original(tmp_path):
    database_path = tmp_path / "missing-jobs.db"
    connection = sqlite3.connect(database_path)
    try:
        connection.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)")
        connection.execute("INSERT INTO unrelated (id) VALUES (1)")
        connection.commit()
    finally:
        connection.close()

    before_connection = sqlite3.connect(database_path)
    try:
        before_rows = before_connection.execute(
            "SELECT * FROM unrelated"
        ).fetchall()
    finally:
        before_connection.close()
    backup = tmp_path / "failure.bak"

    with pytest.raises(migration.MigrationError, match="does not contain a jobs table"):
        migration.apply_migration(database_path, backup)

    connection = sqlite3.connect(database_path)
    try:
        after_rows = connection.execute("SELECT * FROM unrelated").fetchall()
    finally:
        connection.close()

    assert after_rows == before_rows
    assert backup.is_file()
