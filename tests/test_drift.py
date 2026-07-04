import numpy as np
import pytest

from modelwatch.ml.drift import InsufficientDataError, compute_drift_report, compute_psi


def test_psi_is_near_zero_for_identical_distribution():
    rng = np.random.default_rng(1)
    baseline = rng.normal(0, 1, 1000)
    same = rng.normal(0, 1, 300)
    psi = compute_psi(baseline, same, n_bins=10)
    assert psi < 0.1


def test_psi_is_high_for_large_shift():
    rng = np.random.default_rng(1)
    baseline = rng.normal(0, 1, 1000)
    shifted = rng.normal(3, 1, 300)
    psi = compute_psi(baseline, shifted, n_bins=10)
    assert psi > 0.25


def test_psi_flags_mild_shift_above_threshold():
    rng = np.random.default_rng(1)
    baseline = rng.normal(0, 1, 1000)
    mild_shift = rng.normal(0.5, 1, 300)
    psi = compute_psi(baseline, mild_shift, n_bins=10)
    assert 0.25 < psi < 1.0


def test_compute_drift_report_raises_below_min_samples(synthetic_baseline):
    recent = synthetic_baseline[:10]  # too few samples
    with pytest.raises(InsufficientDataError):
        compute_drift_report(
            synthetic_baseline, recent, ["a", "b", "c"], min_samples=100
        )


def test_compute_drift_report_no_alerts_on_stable_data(synthetic_baseline):
    rng = np.random.default_rng(2)
    # Recent data drawn from the exact same distribution as baseline
    recent = rng.normal(loc=[0, 5, -2], scale=[1, 2, 0.5], size=(150, 3))
    report = compute_drift_report(
        synthetic_baseline, recent, ["a", "b", "c"], n_bins=5, min_samples=100
    )
    assert not report.has_alerts


def test_compute_drift_report_flags_shifted_feature(synthetic_baseline):
    rng = np.random.default_rng(3)
    recent = rng.normal(loc=[0, 5, -2], scale=[1, 2, 0.5], size=(150, 3))
    recent[:, 0] += 5  # shift feature "a" hard
    report = compute_drift_report(
        synthetic_baseline, recent, ["a", "b", "c"], n_bins=5, min_samples=100
    )
    assert "a" in report.alerts
    assert "b" not in report.alerts
    assert "c" not in report.alerts
