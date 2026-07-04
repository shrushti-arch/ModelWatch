import time

from modelwatch.db.repository import (
    count_predictions,
    create_drift_scores,
    create_prediction,
    get_latest_drift_run,
    get_recent_predictions,
)


def test_create_and_retrieve_prediction(db_session):
    create_prediction(db_session, features=[1.0, 2.0, 3.0], prediction=1,
                       probability=0.9, latency_ms=12.5)

    rows = get_recent_predictions(db_session, limit=10)
    assert len(rows) == 1
    assert rows[0].features == [1.0, 2.0, 3.0]
    assert rows[0].prediction == 1
    assert rows[0].probability == 0.9


def test_count_predictions(db_session):
    for i in range(5):
        create_prediction(db_session, features=[float(i)], prediction=0,
                           probability=0.5, latency_ms=1.0)
    assert count_predictions(db_session) == 5


def test_recent_predictions_respects_limit(db_session):
    for i in range(10):
        create_prediction(db_session, features=[float(i)], prediction=0,
                           probability=0.5, latency_ms=1.0)
    rows = get_recent_predictions(db_session, limit=3)
    assert len(rows) == 3


def test_create_and_retrieve_drift_scores(db_session):
    create_drift_scores(db_session, {"a": 0.05, "b": 0.4}, alert_threshold=0.25)
    latest = get_latest_drift_run(db_session)
    by_name = {row.feature_name: row for row in latest}

    assert by_name["a"].is_alert is False
    assert by_name["b"].is_alert is True


def test_get_latest_drift_run_only_returns_most_recent(db_session):
    create_drift_scores(db_session, {"a": 0.05}, alert_threshold=0.25)
    time.sleep(0.01)  # guarantee a distinct timestamp for the second run
    create_drift_scores(db_session, {"a": 0.4}, alert_threshold=0.25)

    latest = get_latest_drift_run(db_session)
    assert len(latest) == 1
    assert latest[0].psi == 0.4
