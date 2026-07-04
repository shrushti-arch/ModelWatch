"""
ORM models. Two tables:
  predictions   one row per inference request
  drift_scores  one row per (drift-check run, feature) pair
"""
import json

from sqlalchemy import Boolean, Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    features_json: Mapped[str] = mapped_column(Text, nullable=False)
    prediction: Mapped[int] = mapped_column(Integer, nullable=False)
    probability: Mapped[float] = mapped_column(Float, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)

    @property
    def features(self) -> list[float]:
        return json.loads(self.features_json)


class DriftScore(Base):
    __tablename__ = "drift_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    feature_name: Mapped[str] = mapped_column(String(128), nullable=False)
    psi: Mapped[float] = mapped_column(Float, nullable=False)
    is_alert: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
