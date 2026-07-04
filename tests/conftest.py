import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from modelwatch.db.models import Base


@pytest.fixture
def db_session():
    """A fresh in-memory SQLite DB per test, so tests never touch modelwatch.db."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def synthetic_baseline():
    rng = np.random.default_rng(0)
    # 3 features, 500 baseline samples, roughly normal
    return rng.normal(loc=[0, 5, -2], scale=[1, 2, 0.5], size=(500, 3))
