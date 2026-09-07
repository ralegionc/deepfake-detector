"""Split-conformal prediction for the real/fake decision.

Calibration fixes the *average* probability. Conformal prediction gives a
different and complementary guarantee: with a user-chosen error rate ``alpha``,
the returned label **set** contains the true label at least ``1 - alpha`` of the
time, in finite samples, with no assumption about the model being correct --
only that calibration and test points are exchangeable.

For a two-class problem the set is one of four things, and the two "degenerate"
outcomes are the interesting ones:

===================  ==========================================================
``{fake}``           confident call
``{real}``           confident call
``{real, fake}``     **abstain** -- the evidence does not separate the classes
                     at this error rate. This is the honest output for a
                     heavily-compressed thumbnail, and it is exactly what a
                     bare argmax hides.
``{}`` (empty)       **out of distribution** -- the sample is atypical for
                     *both* classes relative to everything seen in
                     calibration. In practice: a generator or capture pipeline
                     the detector has never encountered. Treat as "refer to a
                     human", not as "real".
===================  ==========================================================

Two variants are provided:

``SplitConformal``
    One global threshold. Guarantees *marginal* coverage: averaged over all
    inputs. It can, and on imbalanced data does, under-cover one class while
    over-covering the other.
``MondrianConformal``
    A separate threshold per class ("class-conditional" / label-conditional
    conformal). Guarantees coverage **within each class**, so it cannot buy a
    good headline number by being reliably right about the majority class. For
    a detector where the cost of missing a fake differs from the cost of
    flagging a real photo, this is the variant you want, and it is the default.

References
----------
Vovk, Gammerman & Shafer, *Algorithmic Learning in a Random World*, 2005.
Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction", 2021.
Sadinle, Lei & Wasserman, "Least Ambiguous Set-Valued Classifiers", JASA 2019.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "LABELS",
    "ConformalResult",
    "SplitConformal",
    "MondrianConformal",
    "build_conformal",
    "coverage_report",
    "risk_coverage_curve",
    "selective_threshold_for_risk",
]

LABELS = ("real", "fake")  # index 0 / 1; "fake" is the positive class
_EPS = 1e-12


def _probs_2col(p_fake) -> np.ndarray:
    """Turn P(fake) into an (n, 2) matrix of [P(real), P(fake)]."""
    p = np.clip(np.asarray(p_fake, dtype=np.float64).ravel(), _EPS, 1 - _EPS)
    return np.stack([1.0 - p, p], axis=1)


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The finite-sample-corrected (1-alpha) quantile of calibration scores.

    The ``ceil((n+1)(1-alpha))/n`` correction is what makes the coverage
    guarantee exact rather than asymptotic. If ``alpha`` is so small that the
    required order statistic exceeds the sample size, the threshold is +inf,
    which correctly yields the full label set -- the honest answer when the
    calibration set is too small to certify that error rate.
    """
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = s.size
    if n == 0:
        return float("inf")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(s[k - 1])


@dataclass
class ConformalResult:
    """Per-sample conformal output."""

    prediction_set: list[str]
    p_values: dict[str, float]
    abstain: bool          # set == {real, fake}: ambiguous
    out_of_distribution: bool  # set == {}: atypical for both classes
    alpha: float
    credibility: float = 0.0   # max p-value: how typical the sample is at all
    confidence: float = 0.0    # 1 - second-largest p-value: how isolated the call is

    def as_dict(self) -> dict:
        return {
            "prediction_set": list(self.prediction_set),
            "p_values": dict(self.p_values),
            "abstain": bool(self.abstain),
            "out_of_distribution": bool(self.out_of_distribution),
            "alpha": float(self.alpha),
            "credibility": float(self.credibility),
            "confidence": float(self.confidence),
        }


class _BaseConformal:
    """Shared machinery. Nonconformity score is ``1 - P(y | x)``."""

    def __init__(self, alpha: float = 0.1):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)
        self.fitted_ = False
        self.cal_scores_: dict[int, np.ndarray] = {}

    # -- scores ------------------------------------------------------------- #
    @staticmethod
    def _scores(p2: np.ndarray, y: np.ndarray) -> np.ndarray:
        return 1.0 - p2[np.arange(len(y)), y.astype(int)]

    def fit(self, p_fake, labels) -> "_BaseConformal":
        p2 = _probs_2col(p_fake)
        y = np.asarray(labels).astype(int)
        if len(y) != len(p2):
            raise ValueError("probs and labels length mismatch")
        self._fit_scores(p2, y)
        self.fitted_ = True
        return self

    def _fit_scores(self, p2: np.ndarray, y: np.ndarray) -> None:
        raise NotImplementedError

    def _threshold(self, cls: int, alpha: float) -> float:
        raise NotImplementedError

    def _check(self):
        if not self.fitted_:
            raise RuntimeError(f"{type(self).__name__} must be fitted first")

    # -- p-values ----------------------------------------------------------- #
    def p_values(self, p_fake) -> np.ndarray:
        """Smoothed conformal p-value per class, shape (n, 2).

        ``p_y = (#{cal scores >= score(x, y)} + 1) / (n_cal + 1)``. Under
        exchangeability this is (super-)uniform when ``y`` is the true label,
        so a small p-value for *every* class means the point is unlike anything
        in calibration.
        """
        self._check()
        p2 = _probs_2col(p_fake)
        out = np.zeros_like(p2)
        for cls in (0, 1):
            cal = self._scores_for(cls)
            n = cal.size
            if n == 0:
                out[:, cls] = 1.0
                continue
            s = 1.0 - p2[:, cls]
            # count of calibration scores >= s, via sorted search
            cal_sorted = np.sort(cal)
            ge = n - np.searchsorted(cal_sorted, s, side="left")
            out[:, cls] = (ge + 1.0) / (n + 1.0)
        return out

    def _scores_for(self, cls: int) -> np.ndarray:
        raise NotImplementedError

    # -- sets --------------------------------------------------------------- #
    def predict_set(self, p_fake, alpha: float | None = None) -> list[list[str]]:
        self._check()
        a = self.alpha if alpha is None else float(alpha)
        p2 = _probs_2col(p_fake)
        thr = {c: self._threshold(c, a) for c in (0, 1)}
        sets = []
        for row in p2:
            s = [LABELS[c] for c in (0, 1) if (1.0 - row[c]) <= thr[c]]
            sets.append(s)
        return sets

    def predict(self, p_fake, alpha: float | None = None) -> list[ConformalResult]:
        a = self.alpha if alpha is None else float(alpha)
        sets = self.predict_set(p_fake, a)
        pvals = self.p_values(p_fake)
        out = []
        for s, pv in zip(sets, pvals):
            srt = np.sort(pv)[::-1]
            out.append(
                ConformalResult(
                    prediction_set=s,
                    p_values={LABELS[c]: float(pv[c]) for c in (0, 1)},
                    abstain=len(s) == 2,
                    out_of_distribution=len(s) == 0,
                    alpha=a,
                    credibility=float(srt[0]),
                    confidence=float(1.0 - srt[1]) if srt.size > 1 else 1.0,
                )
            )
        return out


class SplitConformal(_BaseConformal):
    """Marginal-coverage split conformal: one threshold for both classes."""

    name = "split"

    def _fit_scores(self, p2, y):
        self.all_scores_ = self._scores(p2, y)
        self.cal_scores_ = {0: self.all_scores_, 1: self.all_scores_}

    def _scores_for(self, cls):
        return self.all_scores_

    def _threshold(self, cls, alpha):
        return _conformal_quantile(self.all_scores_, alpha)


class MondrianConformal(_BaseConformal):
    """Class-conditional (Mondrian) conformal: one threshold per class.

    Guarantees ``P(y in C(x) | Y = y) >= 1 - alpha`` for each class separately,
    which is the guarantee you actually need when false negatives (missed
    fakes) and false positives (accused real photos) carry different costs, or
    when the class balance at deployment differs from the benchmark.
    """

    name = "mondrian"

    def _fit_scores(self, p2, y):
        s = self._scores(p2, y)
        self.cal_scores_ = {c: s[y == c] for c in (0, 1)}
        for c in (0, 1):
            if self.cal_scores_[c].size < 10:
                import warnings

                warnings.warn(
                    f"only {self.cal_scores_[c].size} calibration points for class "
                    f"'{LABELS[c]}'; conformal thresholds will be coarse and the "
                    f"smallest certifiable alpha is {1.0 / (self.cal_scores_[c].size + 1):.3f}",
                    stacklevel=3,
                )

    def _scores_for(self, cls):
        return self.cal_scores_.get(cls, np.array([]))

    def _threshold(self, cls, alpha):
        return _conformal_quantile(self.cal_scores_.get(cls, np.array([])), alpha)


_CONFORMAL = {"split": SplitConformal, "mondrian": MondrianConformal}


def build_conformal(name: str = "mondrian", alpha: float = 0.1) -> _BaseConformal:
    key = (name or "mondrian").lower()
    if key not in _CONFORMAL:
        raise ValueError(f"unknown conformal method {name!r}; options: {sorted(_CONFORMAL)}")
    return _CONFORMAL[key](alpha=alpha)


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def coverage_report(
    conformal: _BaseConformal, p_fake, labels, alpha: float | None = None
) -> dict[str, float]:
    """Empirical coverage / set-size statistics on a test split."""
    a = conformal.alpha if alpha is None else float(alpha)
    sets = conformal.predict_set(p_fake, a)
    y = np.asarray(labels).astype(int)
    covered = np.array([LABELS[yi] in s for s, yi in zip(sets, y)], dtype=float)
    sizes = np.array([len(s) for s in sets], dtype=float)

    out = {
        "alpha": a,
        "target_coverage": 1.0 - a,
        "empirical_coverage": float(covered.mean()),
        "avg_set_size": float(sizes.mean()),
        "frac_singleton": float(np.mean(sizes == 1)),
        "frac_abstain": float(np.mean(sizes == 2)),
        "frac_empty": float(np.mean(sizes == 0)),
        "n": int(len(y)),
    }
    for c in (0, 1):
        m = y == c
        if m.any():
            out[f"coverage_{LABELS[c]}"] = float(covered[m].mean())
            out[f"avg_set_size_{LABELS[c]}"] = float(sizes[m].mean())
    # Accuracy restricted to the confident (singleton) calls -- the number a
    # user of the system actually experiences.
    sing = sizes == 1
    if sing.any():
        pred = np.array([LABELS.index(s[0]) for s, k in zip(sets, sing) if k])
        out["selective_accuracy"] = float(np.mean(pred == y[sing]))
        out["selective_coverage"] = float(sing.mean())
    else:
        out["selective_accuracy"] = float("nan")
        out["selective_coverage"] = 0.0
    return out


def risk_coverage_curve(p_fake, labels, n_points: int = 101) -> dict[str, np.ndarray]:
    """Selective-prediction curve using |p - 0.5| as the confidence score.

    At each coverage level we keep only the most confident fraction of samples
    and measure the error rate among them. A useful uncertainty signal makes
    risk fall monotonically as coverage shrinks; a useless one gives a flat
    line. This is a stricter test of the confidence output than calibration
    alone, since it probes *ranking* of uncertainty rather than its average
    level.
    """
    p = np.asarray(p_fake, dtype=np.float64).ravel()
    y = np.asarray(labels).astype(int)
    conf = np.abs(p - 0.5)
    err = ((p >= 0.5).astype(int) != y).astype(float)

    order = np.argsort(-conf)  # most confident first
    err_sorted = err[order]
    cum_err = np.cumsum(err_sorted)
    ks = np.unique(np.linspace(1, len(y), n_points).astype(int))
    coverage = ks / len(y)
    risk = cum_err[ks - 1] / ks

    # Area under the risk-coverage curve; lower is better.
    aurc = float(np.trapezoid(risk, coverage) / (coverage[-1] - coverage[0])) if len(ks) > 1 else float(risk[0])
    return {
        "coverage": coverage,
        "risk": risk,
        "threshold": conf[order][ks - 1],
        "aurc": np.array([aurc]),
    }


def selective_threshold_for_risk(
    p_fake, labels, target_risk: float = 0.05
) -> dict[str, float]:
    """Largest coverage whose selective error rate stays under ``target_risk``.

    Answers the operational question directly: "if I need to be 95% right on
    the cases I actually act on, what fraction of my inbox can I automate?"
    """
    rc = risk_coverage_curve(p_fake, labels)
    ok = rc["risk"] <= target_risk
    if not ok.any():
        return {
            "target_risk": target_risk,
            "achievable": False,
            "coverage": 0.0,
            "confidence_threshold": float("nan"),
            "realised_risk": float("nan"),
        }
    i = int(np.max(np.flatnonzero(ok)))
    return {
        "target_risk": target_risk,
        "achievable": True,
        "coverage": float(rc["coverage"][i]),
        "confidence_threshold": float(rc["threshold"][i]),
        "realised_risk": float(rc["risk"][i]),
    }
