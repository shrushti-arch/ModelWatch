"""
Repository layer — the only place that issues queries against the DB models.
Routes, jobs, and the dashboard all call these functions instead of touching
SQLAlchemy directly. This is what makes it possible to unit test the drift
math and the API without a real database, and to swap SQLite for Postgres
without touching calling code.
"""
import json
import time

from sqlalchemy import func
from sqlalchemy.orm import Session

from modelwatch.db.models import DriftScore, Prediction


def create_prediction(
    db: Session,
    features: list[float],
    prediction: int,
    probability: float,
    latency_ms: float,
) -> Prediction:
    row = Prediction(
        timestamp=time.time(),
        features_json=json.dumps(features),
        prediction=prediction,
        probability=probability,
        latency_ms=latency_ms,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def get_recent_predictions(db: Session, limit: int = 200) -> list[Prediction]:
    return (
        db.query(Prediction)
        .order_by(Prediction.id.desc())
        .limit(limit)
        .all()
    )


def count_predictions(db: Session) -> int:
    return db.query(func.count(Prediction.id)).scalar() or 0


def create_drift_scores(db: Session, scores: dict[str, float], alert_threshold: float) -> None:
    ts = time.time()
    rows = [
        DriftScore(
            timestamp=ts,
            feature_name=name,
            psi=psi,
            is_alert=psi > alert_threshold,
        )
        for name, psi in scores.items()
    ]
    db.add_all(rows)
    db.commit()


def get_recent_drift_scores(db: Session, limit: int = 500) -> list[DriftScore]:
    return (
        db.query(DriftScore)
        .order_by(DriftScore.id.desc())
        .limit(limit)
        .all()
    )


def get_latest_drift_run(db: Session) -> list[DriftScore]:
    """All drift scores from the most recent drift-check run (same timestamp)."""
    latest_ts = db.query(func.max(DriftScore.timestamp)).scalar()
    if latest_ts is None:
        return []
    return db.query(DriftScore).filter(DriftScore.timestamp == latest_ts).all()
