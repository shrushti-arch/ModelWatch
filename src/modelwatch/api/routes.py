import logging
import time
from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from modelwatch.api.deps import get_model
from modelwatch.api.schemas import HealthResponse, PredictRequest, PredictResponse
from modelwatch.db.repository import create_prediction
from modelwatch.db.session import get_db
from modelwatch.ml.registry import load_feature_names

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    n_features = len(load_feature_names())
    return HealthResponse(status="ok", n_features=n_features)


@router.post("/predict", response_model=PredictResponse)
def predict(
    request: PredictRequest,
    model: Any = Depends(get_model),
    db: Session = Depends(get_db),
) -> PredictResponse:
    start = time.perf_counter()

    proba = model.predict_proba([request.features])[0]
    prediction = int(proba.argmax())
    probability = float(proba.max())

    latency_ms = (time.perf_counter() - start) * 1000

    # Logged synchronously here for simplicity. At real production volume
    # this write would go to a queue instead of sitting on the request path.
    create_prediction(db, request.features, prediction, probability, latency_ms)

    logger.info(
        f"prediction={prediction} probability={probability:.3f} latency_ms={latency_ms:.1f}"
    )

    return PredictResponse(prediction=prediction, probability=probability, latency_ms=latency_ms)
