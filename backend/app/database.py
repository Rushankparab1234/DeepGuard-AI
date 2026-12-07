from sqlalchemy import create_engine, event
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import settings


def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
    previous_autocommit = getattr(dbapi_connection, "autocommit", None)
    if previous_autocommit is not None:
        dbapi_connection.autocommit = True

    try:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
        finally:
            cursor.close()
    finally:
        if previous_autocommit is not None:
            dbapi_connection.autocommit = previous_autocommit


def _register_sqlite_foreign_key_listener(target_engine):
    if target_engine.dialect.name == "sqlite":
        event.listen(target_engine, "connect", _enable_sqlite_foreign_keys)


engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False} if settings.database_url.startswith("sqlite") else {},
    pool_pre_ping=True,
)
_register_sqlite_foreign_key_listener(engine)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


def initialize_db() -> None:
    from app.models import Analysis, Job, User  # noqa: F401

    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
