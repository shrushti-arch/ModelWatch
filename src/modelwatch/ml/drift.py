"""
Population Stability Index (PSI) drift detection.

PSI intuition: bucket both distributions into the same bins (defined by the
baseline's percentiles), compare bucket proportions:

    PSI = sum over bins of (actual% - expected%) * ln(actual% / expected%)

Industry rule-of-thumb thresholds:
    < 0.1    no significant shift
    0.1-0.25 moderate shift, worth watching
    > 0.25   significant shift

Tuning note: 10 bins gave clean signal on synthetic normal data but produced
false positives on this dataset's skewed features (e.g. "area error", which
has heavy outliers) at realistic sample sizes. Settings default to 5 bins
and a 100-sample minimum as a result — see tests/test_drift.py.
"""
from dataclasses import dataclass

import numpy as np

from modelwatch.config import get_settings


class InsufficientDataError(RuntimeError):
    """Raised when there isn't enough recent data to compute a reliable PSI."""


@dataclass
class DriftReport:
    scores: dict[str, float]
    alert_threshold: float

    @property
    def alerts(self) -> dict[str, float]:
        return {name: psi for name, psi in self.scores.items() if psi > self.alert_threshold}

    @property
    def has_alerts(self) -> bool:
        return len(self.alerts) > 0


def compute_psi(baseline: np.ndarray, recent: np.ndarray, n_bins: int) -> float:
    """PSI for a single feature. baseline/recent are 1D arrays of raw values."""
    breakpoints = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.percentile(baseline, breakpoints)
    bin_edges[0] -= 1e-6
    bin_edges[-1] += 1e-6

    baseline_counts, _ = np.histogram(baseline, bins=bin_edges)
    recent_counts, _ = np.histogram(recent, bins=bin_edges)

    baseline_pct = baseline_counts / max(len(baseline), 1)
    recent_pct = recent_counts / max(len(recent), 1)

    eps = 1e-4
    baseline_pct = np.clip(baseline_pct, eps, None)
    recent_pct = np.clip(recent_pct, eps, None)

    psi = np.sum((recent_pct - baseline_pct) * np.log(recent_pct / baseline_pct))
    return float(psi)


def compute_drift_report(
    baseline: np.ndarray,
    recent: np.ndarray,
    feature_names: list[str],
    n_bins: int | None = None,
    alert_threshold: float | None = None,
    min_samples: int | None = None,
) -> DriftReport:
    """
    baseline: (n_baseline, n_features) array
    recent:   (n_recent, n_features) array
    """
    settings = get_settings()
    n_bins = n_bins if n_bins is not None else settings.drift_n_bins
    alert_threshold = (
        alert_threshold if alert_threshold is not None else settings.drift_alert_threshold
    )
    min_samples = min_samples if min_samples is not None else settings.drift_min_samples

    if len(recent) < min_samples:
        raise InsufficientDataError(
            f"Only {len(recent)} recent samples, need at least {min_samples}."
        )

    scores = {
        name: compute_psi(baseline[:, i], recent[:, i], n_bins)
        for i, name in enumerate(feature_names)
    }
    return DriftReport(scores=scores, alert_threshold=alert_threshold)
