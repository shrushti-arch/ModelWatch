"""
Trains the classifier and saves artifacts to settings.artifacts_dir:
  model.pkl            trained model
  baseline_data.npy    raw training features (drift detection baseline)
  feature_names.json   feature names, in order
  test_data.npy        held-out data for the traffic-generation script

Run with: python -m modelwatch.ml.train
"""
import json
import logging
import pickle
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from modelwatch.config import get_settings
from modelwatch.logging_config import configure_logging

logger = logging.getLogger(__name__)

RANDOM_STATE = 42


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.environment)

    artifacts_dir = Path(settings.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    data = load_breast_cancer()
    X, y = data.data, data.target
    feature_names = list(data.feature_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    logger.info(f"Train accuracy: {train_acc:.3f}")
    logger.info(f"Test accuracy: {test_acc:.3f}")

    with open(artifacts_dir / settings.model_filename, "wb") as f:
        pickle.dump(model, f)

    np.save(artifacts_dir / settings.baseline_data_filename, X_train)
    np.save(artifacts_dir / "test_data.npy", X_test)

    with open(artifacts_dir / settings.feature_names_filename, "w") as f:
        json.dump(feature_names, f)

    logger.info(f"Artifacts written to {artifacts_dir.resolve()}")


if __name__ == "__main__":
    main()
