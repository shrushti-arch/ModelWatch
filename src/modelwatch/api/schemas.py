from pydantic import BaseModel, Field, field_validator

from modelwatch.ml.registry import ArtifactsNotFoundError, load_feature_names


class PredictRequest(BaseModel):
    features: list[float] = Field(..., description="Raw feature values, same order as training")

    @field_validator("features")
    @classmethod
    def check_length(cls, v: list[float]) -> list[float]:
        try:
            expected = len(load_feature_names())
        except ArtifactsNotFoundError as e:
            raise ValueError(str(e)) from e
        if len(v) != expected:
            raise ValueError(f"Expected {expected} features, got {len(v)}")
        return v


class PredictResponse(BaseModel):
    prediction: int
    probability: float
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    n_features: int


class ErrorResponse(BaseModel):
    detail: str
