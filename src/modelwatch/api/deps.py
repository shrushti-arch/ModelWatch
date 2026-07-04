"""
FastAPI dependencies. Kept separate from routes so tests can override them
(e.g. inject a fake model or a test DB session) without touching route code.
"""
from typing import Any

from modelwatch.ml.registry import load_model


def get_model() -> Any:
    return load_model()
