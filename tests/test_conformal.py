"""Correctness tests for the conformal layer.

The central claim of conformal prediction is a *finite-sample* coverage
guarantee. That claim is checkable by simulation, and it should be checked,
because an off-by-one in the quantile correction produces a method that
under-covers by exactly the amount that makes it useless -- and looks fine.
"""

import numpy as np
import pytest

from dfdetect.conformal import (
    LABELS,
    MondrianConformal,
    SplitConformal,
    _conformal_quantile,
    coverage_report,
    risk_coverage_curve,
    selective_threshold_for_risk,
)


def _synthetic(n=2000, sep=1.2, seed=0, prevalence=0.5):
    """A deliberately imperfect probabilistic classifier."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prevalence).astype(int)
    score = rng.normal(sep * (y - 0.5), 1.0)
    p_fake = 1 / (1 + np.exp(-2 * score))
    return p_fake, y


def _asymmetric(n=6000, seed=0, prevalence=0.15):
    """Rare class is also the *harder* class -- the realistic deepfake setting.

    Authentic photos are plentiful and easy; the fakes worth catching are rare
    and produced by a generator the model handles poorly. A single pooled
    conformal threshold is then dominated by the easy majority class.
    """
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prevalence).astype(int)
    score = np.where(
        y == 1,
        rng.normal(0.5, 2.2, n),    # fakes: weak signal, high variance
        rng.normal(-1.8, 0.7, n),   # reals: strong signal, tight
    )
    return 1 / (1 + np.exp(-score)), y


# --------------------------------------------------------------------------- #
# quantile correction
# --------------------------------------------------------------------------- #
def test_conformal_quantile_uses_the_finite_sample_correction():
    s = np.arange(1, 11, dtype=float)  # n = 10
    # ceil((10+1) * 0.9) = 10 -> the 10th order statistic
    assert _conformal_quantile(s, 0.1) == 10.0
    # ceil((10+1) * 0.8) = 9 -> the 9th
    assert _conformal_quantile(s, 0.2) == 9.0


def test_quantile_is_infinite_when_alpha_is_uncertifiable():
    """With n calibration points the smallest certifiable alpha is 1/(n+1)."""
    s = np.arange(10, dtype=float)
    assert np.isinf(_conformal_quantile(s, 0.01))
    assert np.isinf(_conformal_quantile(np.array([]), 0.5))


# --------------------------------------------------------------------------- #
# the coverage guarantee
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20])
@pytest.mark.parametrize("method", [SplitConformal, MondrianConformal])
def test_marginal_coverage_holds(alpha, method):
    p, y = _synthetic(n=6000, seed=1)
    cal, test = slice(0, 3000), slice(3000, 6000)
    cp = method(alpha=alpha).fit(p[cal], y[cal])
    rep = coverage_report(cp, p[test], y[test])
    # Guarantee is >= 1-alpha; allow a small finite-sample slack downward.
    assert rep["empirical_coverage"] >= (1 - alpha) - 0.03
    # And it should not be absurdly conservative either.
    assert rep["empirical_coverage"] <= (1 - alpha) + 0.12


def test_coverage_holds_across_many_random_calibration_draws():
    """Averaged over calibration splits, coverage should meet the target."""
    alpha = 0.1
    covs = []
    for seed in range(30):
        p, y = _synthetic(n=1200, seed=100 + seed)
        cp = MondrianConformal(alpha=alpha).fit(p[:600], y[:600])
        covs.append(coverage_report(cp, p[600:], y[600:])["empirical_coverage"])
    assert np.mean(covs) >= 1 - alpha


def test_mondrian_gives_per_class_coverage_under_imbalance():
    """The point of Mondrian: marginal coverage can hide a failing minority class."""
    p, y = _synthetic(n=8000, seed=2, prevalence=0.12)
    cal, test = slice(0, 4000), slice(4000, 8000)
    mond = MondrianConformal(alpha=0.1).fit(p[cal], y[cal])
    rep = coverage_report(mond, p[test], y[test])
    assert rep["coverage_real"] >= 0.85
    assert rep["coverage_fake"] >= 0.85  # the rare class is still covered


def test_mondrian_tracks_the_target_per_class_better_than_split():
    """Documents *why* mondrian is the default.

    Split conformal only promises coverage on average, so under imbalance its
    per-class coverage drifts away from the target in both directions -- one
    class over-covered (wastefully wide sets), the other under-covered
    (silently unreliable). Mondrian pins each class to the target. We measure
    the mean absolute deviation from 1-alpha across classes, averaged over
    several draws so the comparison is not a single-seed coincidence.
    """
    alpha, target = 0.1, 0.9
    dev_split, dev_mond = [], []
    for seed in range(12):
        p, y = _asymmetric(n=6000, seed=300 + seed, prevalence=0.15)
        cal, test = slice(0, 3000), slice(3000, 6000)
        for cls, acc in ((SplitConformal, dev_split), (MondrianConformal, dev_mond)):
            rep = coverage_report(
                cls(alpha=alpha).fit(p[cal], y[cal]), p[test], y[test]
            )
            acc.append(
                0.5 * abs(rep["coverage_real"] - target)
                + 0.5 * abs(rep["coverage_fake"] - target)
            )
    assert np.mean(dev_mond) < np.mean(dev_split)
    # And mondrian should sit close to the target on the rare class.
    assert np.mean(dev_mond) < 0.05


# --------------------------------------------------------------------------- #
# set structure and monotonicity
# --------------------------------------------------------------------------- #
def test_smaller_alpha_gives_larger_sets():
    p, y = _synthetic(n=4000, seed=4)
    cp = MondrianConformal(alpha=0.1).fit(p[:2000], y[:2000])
    sizes = [
        np.mean([len(s) for s in cp.predict_set(p[2000:], a)])
        for a in (0.30, 0.20, 0.10, 0.05, 0.01)
    ]
    assert all(sizes[i] <= sizes[i + 1] + 1e-9 for i in range(len(sizes) - 1))


def test_all_sets_are_subsets_of_the_label_space():
    p, y = _synthetic(n=1000, seed=5)
    cp = MondrianConformal(alpha=0.1).fit(p[:500], y[:500])
    for s in cp.predict_set(p[500:]):
        assert set(s) <= set(LABELS)
        assert len(s) == len(set(s))


def test_perfect_classifier_almost_never_abstains():
    p, y = _synthetic(n=4000, sep=8.0, seed=6)
    cp = MondrianConformal(alpha=0.1).fit(p[:2000], y[:2000])
    rep = coverage_report(cp, p[2000:], y[2000:])
    assert rep["avg_set_size"] < 1.15
    assert rep["selective_accuracy"] > 0.95


def test_uninformative_classifier_abstains_a_lot():
    """A model with no signal should say 'I don't know', not guess."""
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, 4000)
    p = rng.uniform(0.3, 0.7, 4000)  # no relationship to y at all
    cp = MondrianConformal(alpha=0.05).fit(p[:2000], y[:2000])
    rep = coverage_report(cp, p[2000:], y[2000:])
    assert rep["frac_abstain"] > 0.5
    assert rep["empirical_coverage"] >= 0.90


# --------------------------------------------------------------------------- #
# p-values
# --------------------------------------------------------------------------- #
def test_pvalues_are_in_range_and_superuniform_for_true_label():
    p, y = _synthetic(n=8000, seed=8)
    cp = MondrianConformal(alpha=0.1).fit(p[:4000], y[:4000])
    pv = cp.p_values(p[4000:])
    assert pv.shape == (4000, 2)
    assert np.all((pv > 0) & (pv <= 1))
    true_pv = pv[np.arange(4000), y[4000:]]
    # Super-uniform: P(p <= t) <= t for the true label.
    for t in (0.05, 0.1, 0.2):
        assert np.mean(true_pv <= t) <= t + 0.03


def test_out_of_distribution_input_yields_an_empty_set():
    """A point unlike anything in calibration should produce no label at all."""
    rng = np.random.default_rng(9)
    # Calibration: the model is always right and always near-certain.
    y_cal = rng.integers(0, 2, 1000)
    p_cal = np.where(y_cal == 1, 0.99, 0.01)
    cp = MondrianConformal(alpha=0.2).fit(p_cal, y_cal)
    # Test point: maximally undecided -- nonconforming for both classes.
    res = cp.predict(np.array([0.5]))[0]
    assert res.prediction_set == []
    assert res.out_of_distribution
    assert res.credibility < 0.05


def test_result_serialises():
    p, y = _synthetic(n=400, seed=10)
    cp = SplitConformal(alpha=0.1).fit(p[:200], y[:200])
    d = cp.predict(p[200:])[0].as_dict()
    assert set(d) >= {"prediction_set", "p_values", "abstain", "out_of_distribution"}


# --------------------------------------------------------------------------- #
# selective prediction
# --------------------------------------------------------------------------- #
def test_risk_decreases_as_coverage_shrinks_for_a_useful_model():
    p, y = _synthetic(n=5000, seed=11)
    rc = risk_coverage_curve(p, y)
    assert rc["risk"][0] <= rc["risk"][-1]  # most-confident subset is more accurate
    assert 0.0 <= rc["aurc"][0] <= 1.0


def test_selective_threshold_finds_an_achievable_operating_point():
    p, y = _synthetic(n=5000, sep=3.0, seed=12)
    s = selective_threshold_for_risk(p, y, target_risk=0.05)
    assert s["achievable"]
    assert 0 < s["coverage"] <= 1
    assert s["realised_risk"] <= 0.05 + 1e-9


def test_impossible_risk_target_is_reported_as_unachievable():
    rng = np.random.default_rng(13)
    y = rng.integers(0, 2, 2000)
    p = rng.uniform(0.45, 0.55, 2000)
    s = selective_threshold_for_risk(p, y, target_risk=0.001)
    assert not s["achievable"]


def test_unfitted_conformal_raises():
    with pytest.raises(RuntimeError):
        SplitConformal().predict_set(np.array([0.5]))


def test_invalid_alpha_rejected():
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            SplitConformal(alpha=bad)


def test_mondrian_warns_when_a_class_has_too_few_calibration_points():
    import warnings

    from dfdetect.conformal import MondrianConformal

    rng = np.random.default_rng(0)
    y = np.array([0] * 7 + [1] * 40)
    p = np.clip(rng.normal(0.2 + 0.6 * y, 0.1), 0.01, 0.99)
    with pytest.warns(UserWarning, match="only 7 calibration points for class 'real'"):
        MondrianConformal(alpha=0.1).fit(p, y)

    y = np.array([0] * 10 + [1] * 40)
    p = np.clip(rng.normal(0.2 + 0.6 * y, 0.1), 0.01, 0.99)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MondrianConformal(alpha=0.1).fit(p, y)
