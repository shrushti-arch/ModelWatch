"""
Runs one drift check against recently logged predictions and persists the
results. Intended to run on a schedule — a cron entry, a k8s CronJob, or a
simple `while true; sleep 60; done` sidecar in docker-compose.

Run with: python -m modelwatch.jobs.drift_check
"""
import logging

import numpy as np
import requests

from modelwatch.config import get_settings
from modelwatch.db.repository import create_drift_scores, get_recent_predictions
from modelwatch.db.session import SessionLocal, init_db
from modelwatch.logging_config import configure_logging
from modelwatch.ml.drift import InsufficientDataError, compute_drift_report
from modelwatch.ml.registry import load_baseline_data, load_feature_names

logger = logging.getLogger(__name__)


def send_slack_alert(webhook_url: str, alerts: dict[str, float]) -> None:
    lines = "\n".join(f"- {name}: PSI={psi:.3f}" for name, psi in alerts.items())
    message = f"ModelWatch drift alert — {len(alerts)} feature(s) over threshold:\n{lines}"
    try:
        resp = requests.post(webhook_url, json={"text": message}, timeout=5)
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to send Slack alert: {e}")


def run() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.environment)
    init_db()

    db = SessionLocal()
    try:
        recent = get_recent_predictions(db, limit=500)
        baseline = load_baseline_data()
        feature_names = load_feature_names()

        if not recent:
            logger.info("No predictions logged yet. Skipping drift check.")
            return

        recent_features = np.array([p.features for p in recent])

        try:
            report = compute_drift_report(baseline, recent_features, feature_names)
        except InsufficientDataError as e:
            logger.info(str(e))
            return

        create_drift_scores(db, report.scores, report.alert_threshold)

        if report.has_alerts:
            logger.warning(f"Drift alert: {len(report.alerts)} feature(s) over threshold: "
                            f"{report.alerts}")
            if settings.slack_webhook_url:
                send_slack_alert(settings.slack_webhook_url, report.alerts)
        else:
            top = sorted(report.scores.items(), key=lambda kv: kv[1], reverse=True)[:3]
            logger.info(f"No alerts. Highest PSI features: {top}")
    finally:
        db.close()


if __name__ == "__main__":
    run()
