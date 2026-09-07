"""Correctness tests for the calibration layer.

These check the *math*, not the model: a calibration module that silently
computes ECE wrong is worse than none at all, because it produces a
confident-looking plot that cannot be falsified by inspection.
"""

import numpy as np
import pytest
from scipy.special import expit, logit

from dfdetect.calibration import (
    IsotonicCalibrator,
    PlattScaler,
    TemperatureScaler,
    brier_decomposition,
    brier_score,
    calibration_report,
    expected_calibration_error,
    maximum_calibration_error,
    negative_log_likelihood,
    reliability_curve,
)


def _make_data(n=4000, temp=1.0, seed=0):
    """Labels drawn from a known true probability, then distorted by ``temp``.

    With ``temp != 1`` the reported probabilities are miscalibrated by exactly
    a known amount, so we can check the calibrator recovers it.
    """
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 2.0, n)
    p_true = expit(z)
    y = rng.binomial(1, p_true)
    p_reported = expit(z * temp)  # temp > 1 => over-confident
    return p_reported, y, p_true


# --------------------------------------------------------------------------- #
# metric correctness
# --------------------------------------------------------------------------- #
def test_ece_is_zero_for_perfectly_calibrated_predictions():
    p, y, p_true = _make_data(n=40000, temp=1.0, seed=1)
    # p == p_true here, so ECE should be at the level of binomial noise only.
    assert expected_calibration_error(p_true, y, n_bins=10) < 0.015


def test_ece_matches_hand_computed_value():
    # Two bins. Bin A: p=0.1 for 10 points, 5 positives -> gap 0.4.
    # Bin B: p=0.9 for 10 points, 9 positives -> gap 0.0.
    p = np.array([0.1] * 10 + [0.9] * 10)
    y = np.array([1] * 5 + [0] * 5 + [1] * 9 + [0] * 1)
    ece = expected_calibration_error(p, y, n_bins=10, mode="positive")
    assert ece == pytest.approx(0.5 * 0.4 + 0.5 * 0.0, abs=1e-9)


def test_mce_is_the_worst_bin():
    p = np.array([0.1] * 10 + [0.9] * 10)
    y = np.array([1] * 5 + [0] * 5 + [1] * 9 + [0] * 1)
    assert maximum_calibration_error(p, y, n_bins=10) == pytest.approx(0.4, abs=1e-9)


def test_perfect_predictions_have_zero_error_everywhere():
    y = np.array([0, 1, 0, 1, 1, 0])
    p = y.astype(float) * (1 - 2e-6) + 1e-6
    assert brier_score(p, y) < 1e-8
    assert expected_calibration_error(p, y) < 1e-4
    assert negative_log_likelihood(p, y) < 1e-4


def test_brier_decomposition_reconstructs_brier():
    p, y, _ = _make_data(n=6000, temp=1.7, seed=2)
    d = brier_decomposition(p, y, n_bins=20)
    recon = d["reliability"] - d["resolution"] + d["uncertainty"]
    assert recon == pytest.approx(d["brier"], abs=5e-3)


def test_reliability_curve_bins_are_exhaustive():
    p, y, _ = _make_data(n=2000, temp=1.4, seed=3)
    rc = reliability_curve(p, y, n_bins=12)
    assert rc.bin_counts.sum() == len(y)
    assert rc.bin_counts.shape == (12,)


def test_adaptive_bins_roughly_equal_mass():
    p, y, _ = _make_data(n=3000, temp=1.0, seed=4)
    rc = reliability_curve(p, y, n_bins=10, strategy="quantile")
    counts = rc.bin_counts[rc.bin_counts > 0]
    assert counts.max() / counts.min() < 2.0


# --------------------------------------------------------------------------- #
# calibrator behaviour
# --------------------------------------------------------------------------- #
def test_temperature_scaling_recovers_the_known_distortion():
    # Reported probs are logits scaled by 2.0 => over-confident.
    # The fitted temperature should be close to 2.0 to undo it.
    p, y, _ = _make_data(n=20000, temp=2.0, seed=5)
    ts = TemperatureScaler().fit(p, y)
    assert ts.temperature_ == pytest.approx(2.0, rel=0.12)


def test_calibration_reduces_ece_for_overconfident_model():
    p, y, _ = _make_data(n=8000, temp=2.5, seed=6)
    before = expected_calibration_error(p, y)
    for cal in (TemperatureScaler(), PlattScaler(), IsotonicCalibrator()):
        after = expected_calibration_error(cal.fit_transform(p, y), y)
        assert after < before, f"{cal.name} failed to improve ECE"
        assert after < 0.05


def test_calibration_reduces_ece_for_underconfident_model():
    p, y, _ = _make_data(n=8000, temp=0.4, seed=7)
    before = expected_calibration_error(p, y)
    after = expected_calibration_error(TemperatureScaler().fit_transform(p, y), y)
    assert after < before


def test_temperature_and_platt_preserve_ranking():
    """Monotone calibration must not change AUROC -- a key safety property."""
    from sklearn.metrics import roc_auc_score

    p, y, _ = _make_data(n=5000, temp=2.0, seed=8)
    auc0 = roc_auc_score(y, p)
    for cal in (TemperatureScaler(), PlattScaler()):
        auc1 = roc_auc_score(y, cal.fit_transform(p, y))
        assert auc1 == pytest.approx(auc0, abs=1e-9)


def test_identity_calibrator_is_a_noop():
    from dfdetect.calibration import IdentityCalibrator

    p, y, _ = _make_data(n=500, temp=1.8, seed=9)
    out = IdentityCalibrator().fit_transform(p, y)
    assert np.allclose(out, np.clip(p, 1e-6, 1 - 1e-6))


def test_unfitted_calibrator_raises():
    with pytest.raises(RuntimeError):
        TemperatureScaler().transform(np.array([0.5]))


def test_calibrator_output_is_a_valid_probability():
    p, y, _ = _make_data(n=1000, temp=3.0, seed=10)
    for cal in (TemperatureScaler(), PlattScaler(), IsotonicCalibrator()):
        out = cal.fit_transform(p, y)
        assert np.all(out > 0) and np.all(out < 1)
        assert np.all(np.isfinite(out))


def test_report_contains_bootstrap_interval_bracketing_the_point_estimate():
    p, y, _ = _make_data(n=2000, temp=1.6, seed=11)
    rep = calibration_report(p, y, n_boot=200)
    assert rep["ece_lo"] <= rep["ece"] <= rep["ece_hi"]
    assert rep["brier_lo"] <= rep["brier"] <= rep["brier_hi"]
    assert rep["n"] == 2000


def test_platt_handles_shifted_base_rate():
    """Temperature scaling cannot fix a prevalence shift; Platt can."""
    rng = np.random.default_rng(12)
    n = 8000
    z = rng.normal(0, 2.0, n)
    y = rng.binomial(1, expit(z))
    p_shifted = expit(z + 1.5)  # systematic upward bias
    ece_temp = expected_calibration_error(
        TemperatureScaler().fit_transform(p_shifted, y), y
    )
    ece_platt = expected_calibration_error(
        PlattScaler().fit_transform(p_shifted, y), y
    )
    assert ece_platt < ece_temp


def test_logit_roundtrip_is_stable_at_extremes():
    p = np.array([1e-12, 1e-6, 0.5, 1 - 1e-6, 1.0])
    out = TemperatureScaler().fit(np.array([0.2, 0.8]), np.array([0, 1])).transform(p)
    assert np.all(np.isfinite(out))
    assert np.all((out > 0) & (out < 1))
