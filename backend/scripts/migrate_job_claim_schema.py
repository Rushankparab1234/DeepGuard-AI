from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


EXPECTED_COLUMNS = {
    "worker_owner": "VARCHAR(128)",
    "claimed_at": "DATETIME",
    "lease_expires_at": "DATETIME",
    "heartbeat_at": "DATETIME",
    "claim_generation": "INTEGER",
    "available_at": "DATETIME",
}

EXPECTED_INDEXES = {
    "ix_jobs_status_available_created_id": (
        "status",
        "available_at",
        "created_at",
        "id",
    ),
    "ix_jobs_status_lease": (
        "status",
        "lease_expires_at",
    ),
}


class MigrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class MigrationInspection:
    database: str
    jobs_table_present: bool
    existing_columns: dict[str, str]
    missing_columns: list[str]
    existing_indexes: dict[str, list[str]]
    missing_indexes: list[str]


def _resolve_database(database: str | Path) -> Path:
    path = Path(database).expanduser().resolve()
    if not path.is_file():
        raise MigrationError(f"Database file does not exist: {path}")
    return path


def _read_only_connection(database: Path) -> sqlite3.Connection:
    uri = f"{database.as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _quoted_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def inspect_database(database: str | Path) -> MigrationInspection:
    database_path = _resolve_database(database)
    with _read_only_connection(database_path) as connection:
        jobs_row = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='jobs'"
        ).fetchone()
        jobs_table_present = jobs_row is not None

        existing_columns: dict[str, str] = {}
        if jobs_table_present:
            for row in connection.execute('PRAGMA table_info("jobs")'):
                existing_columns[str(row[1])] = str(row[2])

        existing_indexes: dict[str, list[str]] = {}
        if jobs_table_present:
            for index_row in connection.execute('PRAGMA index_list("jobs")'):
                index_name = str(index_row[1])
                if not index_name.startswith("sqlite_"):
                    index_columns = [
                        str(column_row[2])
                        for column_row in connection.execute(
                            f"PRAGMA index_info({_quoted_identifier(index_name)})"
                        )
                    ]
                    existing_indexes[index_name] = index_columns

        missing_columns = [
            column_name
            for column_name in EXPECTED_COLUMNS
            if column_name not in existing_columns
        ]
        missing_indexes = [
            index_name
            for index_name, expected_columns in EXPECTED_INDEXES.items()
            if existing_indexes.get(index_name) != list(expected_columns)
        ]

    return MigrationInspection(
        database=str(database_path),
        jobs_table_present=jobs_table_present,
        existing_columns=existing_columns,
        missing_columns=missing_columns,
        existing_indexes=existing_indexes,
        missing_indexes=missing_indexes,
    )


def _create_backup(database: Path, backup: Path) -> None:
    if backup.exists():
        raise MigrationError(f"Backup already exists; refusing to overwrite: {backup}")
    if not backup.parent.is_dir():
        raise MigrationError(f"Backup directory does not exist: {backup.parent}")

    temporary = backup.parent / (
        f".{backup.name}.{uuid.uuid4().hex}.tmp"
    )

    source_connection = None
    temporary_connection = None
    try:
        source_connection = sqlite3.connect(str(database), timeout=5)
        temporary_connection = sqlite3.connect(str(temporary), timeout=5)
        source_connection.backup(temporary_connection)
        temporary_connection.close()
        temporary_connection = None
        source_connection.close()
        source_connection = None

        if not temporary.is_file() or temporary.stat().st_size <= 0:
            raise MigrationError("Backup verification failed: backup is missing or empty")

        try:
            os.link(str(temporary), str(backup))
        except FileExistsError as exc:
            raise MigrationError(
                f"Backup already exists; refusing to overwrite: {backup}"
            ) from exc
        finally:
            if temporary.exists():
                temporary.unlink()

        if not backup.is_file() or backup.stat().st_size <= 0:
            raise MigrationError("Backup verification failed: backup is missing or empty")
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    finally:
        if temporary_connection is not None:
            temporary_connection.close()
        if source_connection is not None:
            source_connection.close()


def _index_sql() -> Iterable[str]:
    yield (
        'CREATE INDEX IF NOT EXISTS "ix_jobs_status_available_created_id" '
        'ON "jobs" ("status", "available_at", "created_at", "id")'
    )
    yield (
        'CREATE INDEX IF NOT EXISTS "ix_jobs_status_lease" '
        'ON "jobs" ("status", "lease_expires_at")'
    )


def _index_columns(connection: sqlite3.Connection, index_name: str) -> list[str]:
    rows = connection.execute(
        f"PRAGMA index_info({_quoted_identifier(index_name)})"
    ).fetchall()
    return [str(row[2]) for row in rows]


def apply_migration(database: str | Path, backup: str | Path) -> MigrationInspection:
    database_path = _resolve_database(database)
    backup_path = Path(backup).expanduser().resolve()
    _create_backup(database_path, backup_path)

    connection = sqlite3.connect(str(database_path), timeout=5)
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("BEGIN IMMEDIATE")

        jobs_row = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='jobs'"
        ).fetchone()
        if jobs_row is None:
            raise MigrationError("The selected database does not contain a jobs table")

        existing_columns = {
            str(row[1]): str(row[2])
            for row in connection.execute('PRAGMA table_info("jobs")')
        }

        column_sql = {
            "worker_owner": "ALTER TABLE jobs ADD COLUMN worker_owner VARCHAR(128)",
            "claimed_at": "ALTER TABLE jobs ADD COLUMN claimed_at DATETIME",
            "lease_expires_at": (
                "ALTER TABLE jobs ADD COLUMN lease_expires_at DATETIME"
            ),
            "heartbeat_at": "ALTER TABLE jobs ADD COLUMN heartbeat_at DATETIME",
            "claim_generation": (
                "ALTER TABLE jobs ADD COLUMN claim_generation "
                "INTEGER NOT NULL DEFAULT 0"
            ),
            "available_at": "ALTER TABLE jobs ADD COLUMN available_at DATETIME",
        }
        for column_name in (
            "worker_owner",
            "claimed_at",
            "lease_expires_at",
            "heartbeat_at",
            "claim_generation",
            "available_at",
        ):
            if column_name not in existing_columns:
                connection.execute(column_sql[column_name])

        if "claim_generation" in existing_columns:
            connection.execute(
                "UPDATE jobs SET claim_generation = 0 "
                "WHERE claim_generation IS NULL"
            )
        else:
            connection.execute(
                "UPDATE jobs SET claim_generation = 0 "
                "WHERE claim_generation IS NULL"
            )

        for index_name, expected_columns in EXPECTED_INDEXES.items():
            existing_columns = _index_columns(connection, index_name)
            if existing_columns and existing_columns != list(expected_columns):
                connection.execute(
                    f'DROP INDEX {_quoted_identifier(index_name)}'
                )
                existing_columns = []
            if existing_columns != list(expected_columns):
                connection.execute(
                    next(
                        statement
                        for statement in _index_sql()
                        if f'"{index_name}"' in statement
                    )
                )

        integrity = connection.execute("PRAGMA integrity_check").fetchone()
        if integrity is None or str(integrity[0]).lower() != "ok":
            raise MigrationError(
                f"SQLite integrity check failed after migration: {integrity}"
            )
        foreign_key_violations = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchmany(1)
        if foreign_key_violations:
            raise MigrationError(
                "SQLite foreign-key check failed after migration"
            )

        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

    return inspect_database(database_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect or apply the DeepGuard Job claim-schema migration."
    )
    parser.add_argument(
        "--database",
        required=True,
        help="Explicit path to the SQLite database to inspect or migrate.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply the migration. Requires --backup.",
    )
    parser.add_argument(
        "--backup",
        help="Explicit backup path. It must not already exist.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        database_path = _resolve_database(args.database)
        if not args.apply:
            inspection = inspect_database(database_path)
            print(json.dumps(asdict(inspection), indent=2, sort_keys=True))
            return 0

        if not args.backup:
            raise MigrationError("--backup is required when --apply is used")

        inspection = apply_migration(database_path, args.backup)
        print(
            json.dumps(
                {
                    "applied": True,
                    "backup": str(Path(args.backup).expanduser().resolve()),
                    "inspection": asdict(inspection),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    except MigrationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except sqlite3.Error as exc:
        print(f"ERROR: SQLite operation failed: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"ERROR: Migration failed: {exc}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
