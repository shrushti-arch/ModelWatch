"""
Loads model artifacts once and caches them in memory. The API and drift job
both use these instead of re-reading from disk on every call.
"""
import json
import pickle
from functools import lru_cache
from typing import Any

import numpy as np

from modelwatch.config import get_settings


class ArtifactsNotFoundError(RuntimeError):
    """Raised when model artifacts haven't been generated yet."""


@lru_cache
def load_model() -> Any:
    settings = get_settings()
    try:
        with open(settings.model_path, "rb") as f:
            return pickle.load(f)
    except FileNotFoundError as e:
        raise ArtifactsNotFoundError(
            f"Model not found at {settings.model_path}. "
            f"Run `python -m modelwatch.ml.train` first."
        ) from e


@lru_cache
def load_feature_names() -> list[str]:
    settings = get_settings()
    try:
        with open(settings.feature_names_path) as f:
            return json.load(f)
    except FileNotFoundError as e:
        raise ArtifactsNotFoundError(
            f"Feature names not found at {settings.feature_names_path}. "
            f"Run `python -m modelwatch.ml.train` first."
        ) from e


@lru_cache
def load_baseline_data() -> np.ndarray:
    settings = get_settings()
    try:
        return np.load(settings.baseline_data_path)
    except FileNotFoundError as e:
        raise ArtifactsNotFoundError(
            f"Baseline data not found at {settings.baseline_data_path}. "
            f"Run `python -m modelwatch.ml.train` first."
        ) from e


def clear_cache() -> None:
    """Used by tests to force artifacts to reload between test cases."""
    load_model.cache_clear()
    load_feature_names.cache_clear()
    load_baseline_data.cache_clear()
