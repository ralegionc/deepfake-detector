"""Probability calibration and calibration diagnostics.

A detector that says "fake" is much less useful than one that says "fake, and
when I say 87% I am right 87% of the time". This module supplies

* three post-hoc calibrators fitted on a **held-out calibration split**
  (never on the training split -- fitting a calibrator on the data the
  classifier memorised is the single most common way to produce a calibration
  plot that lies),
* the standard scalar diagnostics (ECE, MCE, adaptive ECE, Brier + its
  Murphy decomposition, NLL), and
* bootstrap confidence intervals, because ECE on a few hundred calibration
  points is itself a noisy estimate and reporting it bare overstates certainty.

Notes on ECE
------------
Equal-width binned ECE is biased upward and the bias grows as bins get
emptier, so :func:`expected_calibration_error` also offers equal-mass
("adaptive") bins, and :func:`calibration_report` reports both. Treat ECE as a
comparative diagnostic between models on the same data, not as an absolute
physical quantity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

__all__ = [
    "TemperatureScaler",
    "PlattScaler",
    "IsotonicCalibrator",
    "IdentityCalibrator",
    "AutoCalibrator",
    "build_calibrator",
    "expected_calibration_error",
    "maximum_calibration_error",
    "brier_score",
    "brier_decomposition",
    "negative_log_likelihood",
    "reliability_curve",
    "calibration_report",
    "bootstrap_ci",
]

_EPS = 1e-12


def _clip_probs(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def _to_logit(p: np.ndarray) -> np.ndarray:
    return logit(_clip_probs(p))


# --------------------------------------------------------------------------- #
# calibrators
# --------------------------------------------------------------------------- #
class _BaseCalibrator:
    """Maps uncalibrated P(positive) to calibrated P(positive)."""

    name = "base"
    fitted_: bool = False

    def fit(self, probs: np.ndarray, labels: np.ndarray) -> "_BaseCalibrator":
        raise NotImplementedError

    def transform(self, probs: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit_transform(self, probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
        return self.fit(probs, labels).transform(probs)

    def _check(self) -> None:
        if not self.fitted_:
            raise RuntimeError(f"{type(self).__name__} must be fitted first")


class IdentityCalibrator(_BaseCalibrator):
    """No-op, for measuring how bad the raw model is."""

    name = "identity"

    def fit(self, probs, labels):
        self.fitted_ = True
        return self

    def transform(self, probs):
        return _clip_probs(probs)


class TemperatureScaler(_BaseCalibrator):
    """Single-parameter temperature scaling (Guo et al., ICML 2017).

    Divides the logit by a learned temperature ``T`` chosen to minimise NLL on
    the calibration split. ``T > 1`` softens over-confident predictions;
    ``T < 1`` sharpens under-confident ones. Because it has exactly one
    parameter it is monotone (so AUROC/ranking is untouched) and it essentially
    cannot overfit a calibration set of realistic size -- which is why it is
    the default here.
    """

    name = "temperature"

    def __init__(self, bounds: tuple[float, float] = (0.05, 20.0)):
        self.bounds = bounds
        self.temperature_: float = 1.0

    def fit(self, probs, labels):
        z = _to_logit(probs)
        y = np.asarray(labels, dtype=np.float64)

        def nll(t: float) -> float:
            p = _clip_probs(expit(z / t))
            return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

        res = minimize_scalar(nll, bounds=self.bounds, method="bounded")
        self.temperature_ = float(res.x)
        self.fitted_ = True
        return self

    def transform(self, probs):
        self._check()
        return _clip_probs(expit(_to_logit(probs) / self.temperature_))

    def __repr__(self):
        return f"TemperatureScaler(T={self.temperature_:.3f})"


class PlattScaler(_BaseCalibrator):
    """Two-parameter logistic (Platt) scaling: sigma(a * logit(p) + b).

    Adds a bias term on top of temperature scaling, which matters when the
    calibration split has a different class balance from the training split
    (common in deepfake work, where "in the wild" prevalence is far below the
    50/50 of a benchmark).
    """

    name = "platt"

    def __init__(self):
        self.a_: float = 1.0
        self.b_: float = 0.0
        self._lr: LogisticRegression | None = None

    def fit(self, probs, labels):
        z = _to_logit(probs).reshape(-1, 1)
        y = np.asarray(labels).astype(int)
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(z, y)
        self._lr = lr
        self.a_ = float(lr.coef_[0, 0])
        self.b_ = float(lr.intercept_[0])
        self.fitted_ = True
        return self

    def transform(self, probs):
        self._check()
        return _clip_probs(expit(self.a_ * _to_logit(probs) + self.b_))

    def __repr__(self):
        return f"PlattScaler(a={self.a_:.3f}, b={self.b_:.3f})"


class IsotonicCalibrator(_BaseCalibrator):
    """Non-parametric monotone calibration.

    Strictly more flexible than Platt/temperature and can fix non-sigmoidal
    miscalibration, but it is piecewise-constant and *will* overfit a small
    calibration split -- with a few hundred points it tends to produce
    optimistic in-sample ECE and blocky, unusable probabilities. Included so
    the comparison is honest, not because it is usually the right pick.
    """

    name = "isotonic"

    def __init__(self):
        self._iso: IsotonicRegression | None = None

    def fit(self, probs, labels):
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(np.asarray(probs, dtype=np.float64), np.asarray(labels, dtype=np.float64))
        self._iso = iso
        self.fitted_ = True
        return self

    def transform(self, probs):
        self._check()
        assert self._iso is not None
        return _clip_probs(self._iso.predict(np.asarray(probs, dtype=np.float64)))


class AutoCalibrator(_BaseCalibrator):
    """Selects among the calibrators by held-out ECE, then refits the winner.

    Which calibrator wins is genuinely data-dependent, so hard-coding one is a
    guess. Temperature scaling minimises NLL, and NLL-optimal is *not*
    ECE-optimal: a single monotone parameter cannot repair miscalibration whose
    shape is not sigmoidal, and chasing NLL can push ECE up while doing so.
    Isotonic can fix that shape but needs enough calibration data not to
    overfit. This picks empirically, using repeated random splits *inside* the
    calibration set so the comparison is not decided by one lucky split, and
    it includes ``identity`` so "leave it alone" can win -- which it should
    whenever no calibrator beats the raw model.
    """

    name = "auto"

    def __init__(self, candidates=("identity", "temperature", "platt", "isotonic"),
                 n_splits: int = 5, seed: int = 0):
        self.candidates = tuple(candidates)
        self.n_splits = n_splits
        self.seed = seed
        self.choice_: str = "identity"
        self.scores_: dict[str, float] = {}
        self._inner: _BaseCalibrator | None = None

    def fit(self, probs, labels):
        p = np.asarray(probs, dtype=np.float64)
        y = np.asarray(labels).astype(int)
        rng = np.random.default_rng(self.seed)
        n = len(y)

        scores: dict[str, list[float]] = {c: [] for c in self.candidates}
        if n >= 40:
            for _ in range(self.n_splits):
                perm = rng.permutation(n)
                a, b = perm[: n // 2], perm[n // 2 :]
                if len(np.unique(y[a])) < 2 or len(np.unique(y[b])) < 2:
                    continue
                for c in self.candidates:
                    try:
                        cal = _CALIBRATORS[c]().fit(p[a], y[a])
                        scores[c].append(
                            expected_calibration_error(cal.transform(p[b]), y[b], 10)
                        )
                    except Exception:
                        scores[c].append(float("inf"))

        if any(scores[c] for c in self.candidates):
            self.scores_ = {
                c: float(np.mean(v)) if v else float("inf")
                for c, v in scores.items()
            }
            self.choice_ = min(self.scores_, key=self.scores_.get)
        else:
            # Too little calibration data to choose reliably: temperature
            # scaling is the safe default because it cannot overfit.
            self.choice_ = "temperature"
            self.scores_ = {}

        self._inner = _CALIBRATORS[self.choice_]().fit(p, y)
        self.fitted_ = True
        return self

    def transform(self, probs):
        self._check()
        assert self._inner is not None
        return self._inner.transform(probs)

    def __repr__(self):
        if self.scores_:
            tbl = "  ".join(f"{k}={v:.4f}" for k, v in sorted(self.scores_.items()))
            return f"AutoCalibrator(choice={self.choice_!r}, held-out ECE: {tbl})"
        return f"AutoCalibrator(choice={self.choice_!r}, insufficient data to select)"


_CALIBRATORS = {
    "identity": IdentityCalibrator,
    "none": IdentityCalibrator,
    "temperature": TemperatureScaler,
    "platt": PlattScaler,
    "isotonic": IsotonicCalibrator,
    "auto": AutoCalibrator,
}


def build_calibrator(name: str) -> _BaseCalibrator:
    key = (name or "temperature").lower()
    if key not in _CALIBRATORS:
        raise ValueError(f"unknown calibrator {name!r}; options: {sorted(_CALIBRATORS)}")
    return _CALIBRATORS[key]()


# --------------------------------------------------------------------------- #
# diagnostics
# --------------------------------------------------------------------------- #
def _bin_edges(probs: np.ndarray, n_bins: int, strategy: str) -> np.ndarray:
    if strategy == "uniform":
        return np.linspace(0.0, 1.0, n_bins + 1)
    if strategy == "quantile":
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(probs, qs))
        edges[0], edges[-1] = 0.0, 1.0
        return edges
    raise ValueError("strategy must be 'uniform' or 'quantile'")


def _confidence_and_correct(
    probs: np.ndarray, labels: np.ndarray, mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return (score, target) pairs whose agreement defines calibration.

    ``mode="confidence"`` uses top-label confidence max(p, 1-p) against
    correctness -- the classic Guo et al. formulation. ``mode="positive"``
    uses P(positive) against the actual label, which is the quantity a user of
    a deepfake detector actually reads off the screen.
    """
    p = _clip_probs(probs)
    y = np.asarray(labels).astype(int)
    if mode == "positive":
        return p, y.astype(float)
    if mode == "confidence":
        conf = np.maximum(p, 1 - p)
        pred = (p >= 0.5).astype(int)
        return conf, (pred == y).astype(float)
    raise ValueError("mode must be 'positive' or 'confidence'")


def expected_calibration_error(
    probs, labels, n_bins: int = 15, strategy: str = "uniform", mode: str = "positive"
) -> float:
    """Sample-weighted mean |accuracy - confidence| across bins."""
    s, t = _confidence_and_correct(np.asarray(probs), np.asarray(labels), mode)
    edges = _bin_edges(s, n_bins, strategy)
    idx = np.clip(np.digitize(s, edges[1:-1], right=False), 0, len(edges) - 2)
    total = 0.0
    n = len(s)
    for b in range(len(edges) - 1):
        m = idx == b
        if not m.any():
            continue
        total += (m.sum() / n) * abs(t[m].mean() - s[m].mean())
    return float(total)


def maximum_calibration_error(
    probs, labels, n_bins: int = 15, strategy: str = "uniform", mode: str = "positive",
    min_count: int = 5,
) -> float:
    """Worst-bin calibration gap, ignoring bins with fewer than ``min_count``."""
    s, t = _confidence_and_correct(np.asarray(probs), np.asarray(labels), mode)
    edges = _bin_edges(s, n_bins, strategy)
    idx = np.clip(np.digitize(s, edges[1:-1], right=False), 0, len(edges) - 2)
    worst = 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() < min_count:
            continue
        worst = max(worst, abs(t[m].mean() - s[m].mean()))
    return float(worst)


def brier_score(probs, labels) -> float:
    p = _clip_probs(probs)
    y = np.asarray(labels, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def brier_decomposition(probs, labels, n_bins: int = 15) -> dict[str, float]:
    """Murphy decomposition: Brier = reliability - resolution + uncertainty.

    *reliability* is the calibration term (lower is better), *resolution* is
    how far the forecasts move away from the base rate (higher is better), and
    *uncertainty* is the irreducible variance of the labels. Reporting all
    three separates "my probabilities are wrong" from "this problem is hard".
    """
    p = _clip_probs(probs)
    y = np.asarray(labels, dtype=np.float64)
    n = len(y)
    base = float(y.mean())
    edges = _bin_edges(p, n_bins, "uniform")
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, len(edges) - 2)

    rel = res = 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        k = int(m.sum())
        if k == 0:
            continue
        pk, yk = float(p[m].mean()), float(y[m].mean())
        rel += k / n * (pk - yk) ** 2
        res += k / n * (yk - base) ** 2
    unc = base * (1 - base)
    return {
        "brier": brier_score(p, y),
        "reliability": float(rel),
        "resolution": float(res),
        "uncertainty": float(unc),
    }


def negative_log_likelihood(probs, labels) -> float:
    p = _clip_probs(probs)
    y = np.asarray(labels, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


@dataclass
class ReliabilityCurve:
    bin_centers: np.ndarray
    bin_confidence: np.ndarray
    bin_accuracy: np.ndarray
    bin_counts: np.ndarray
    edges: np.ndarray = field(default_factory=lambda: np.array([]))


def reliability_curve(
    probs, labels, n_bins: int = 15, strategy: str = "uniform", mode: str = "positive"
) -> ReliabilityCurve:
    s, t = _confidence_and_correct(np.asarray(probs), np.asarray(labels), mode)
    edges = _bin_edges(s, n_bins, strategy)
    idx = np.clip(np.digitize(s, edges[1:-1], right=False), 0, len(edges) - 2)
    centers, conf, acc, cnt = [], [], [], []
    for b in range(len(edges) - 1):
        m = idx == b
        centers.append(0.5 * (edges[b] + edges[b + 1]))
        cnt.append(int(m.sum()))
        conf.append(float(s[m].mean()) if m.any() else np.nan)
        acc.append(float(t[m].mean()) if m.any() else np.nan)
    return ReliabilityCurve(
        np.asarray(centers), np.asarray(conf), np.asarray(acc),
        np.asarray(cnt), edges,
    )


def bootstrap_ci(
    fn, probs, labels, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Percentile bootstrap CI for any metric ``fn(probs, labels)``."""
    rng = np.random.default_rng(seed)
    p, y = np.asarray(probs), np.asarray(labels)
    n = len(y)
    point = float(fn(p, y))
    if n < 5:
        return point, float("nan"), float("nan")
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            vals[i] = fn(p[idx], y[idx])
        except Exception:
            vals[i] = np.nan
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def calibration_report(
    probs, labels, n_bins: int = 15, n_boot: int = 500, seed: int = 0
) -> dict[str, float]:
    """Full scalar calibration summary with bootstrap CIs on ECE and Brier.

    Caveat on ``ece_lo``/``ece_hi``: binned ECE is a *positively biased*
    statistic -- it is an average of absolute values, so sampling noise can
    only push it up. For a nearly-calibrated model the percentile bootstrap
    interval can therefore sit slightly above the point estimate rather than
    bracketing it. That is the bias showing, not a bug; read the interval as
    "how much of this ECE is noise" rather than as a confidence interval on a
    true value. The Brier interval has no such issue and brackets normally.
    """
    p, y = np.asarray(probs), np.asarray(labels)
    ece_pt, ece_lo, ece_hi = bootstrap_ci(
        lambda a, b: expected_calibration_error(a, b, n_bins, "uniform"),
        p, y, n_boot=n_boot, seed=seed,
    )
    brier_pt, brier_lo, brier_hi = bootstrap_ci(
        brier_score, p, y, n_boot=n_boot, seed=seed
    )
    dec = brier_decomposition(p, y, n_bins)
    return {
        "ece": ece_pt,
        "ece_lo": ece_lo,
        "ece_hi": ece_hi,
        "ece_adaptive": expected_calibration_error(p, y, n_bins, "quantile"),
        "ece_confidence": expected_calibration_error(
            p, y, n_bins, "uniform", mode="confidence"
        ),
        "mce": maximum_calibration_error(p, y, n_bins),
        "brier": brier_pt,
        "brier_lo": brier_lo,
        "brier_hi": brier_hi,
        "reliability": dec["reliability"],
        "resolution": dec["resolution"],
        "uncertainty": dec["uncertainty"],
        "nll": negative_log_likelihood(p, y),
        "mean_pred": float(np.mean(_clip_probs(p))),
        "base_rate": float(np.mean(np.asarray(y, dtype=float))),
        "n": int(len(y)),
    }
