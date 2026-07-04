import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from modelwatch.api.deps import get_model
from modelwatch.api.main import app
from modelwatch.db.models import Base
from modelwatch.db.session import get_db


class FakeModel:
    """Avoids depending on real trained artifacts in unit tests."""

    def predict_proba(self, X):
        return np.array([[0.2, 0.8] for _ in X])


@pytest.fixture
def client(monkeypatch):
    # Isolated in-memory DB for the whole test session
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    TestSessionLocal = sessionmaker(bind=engine)

    def override_get_db():
        db = TestSessionLocal()
        try:
            yield db
        finally:
            db.close()

    def override_get_model():
        return FakeModel()

    # Both routes.py and schemas.py did `from ...registry import load_feature_names`,
    # which binds a local reference in each module's namespace — patching the
    # source function after that wouldn't affect either call site, so both
    # need patching directly.
    monkeypatch.setattr(
        "modelwatch.api.schemas.load_feature_names", lambda: ["f1", "f2", "f3"]
    )
    monkeypatch.setattr(
        "modelwatch.api.routes.load_feature_names", lambda: ["f1", "f2", "f3"]
    )

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_model] = override_get_model

    with TestClient(app) as c:
        yield c

    app.dependency_overrides.clear()


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_returns_prediction(client):
    resp = client.post("/predict", json={"features": [1.0, 2.0, 3.0]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] == 1
    assert body["probability"] == 0.8
    assert body["latency_ms"] >= 0


def test_predict_rejects_wrong_feature_count(client):
    resp = client.post("/predict", json={"features": [1.0, 2.0]})  # expects 3
    assert resp.status_code == 422
