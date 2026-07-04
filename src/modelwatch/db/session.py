"""
Engine + session management. `get_db` is a FastAPI dependency that yields a
session and guarantees it's closed after the request, even on error.
"""
from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from modelwatch.config import get_settings
from modelwatch.db.models import Base

settings = get_settings()

# check_same_thread is only needed for SQLite; harmless to pass always guarded
connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}

engine = create_engine(settings.database_url, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def init_db() -> None:
    """Create tables if they don't exist. Call once at startup.

    For a real production system this would be replaced by Alembic
    migrations so schema changes are versioned — fine for this project's
    scope, but worth naming as the next step if asked.
    """
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
