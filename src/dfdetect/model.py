"""End-to-end detector: features -> linear classifier -> calibrator -> conformal.

The split discipline is the whole point, so it is stated explicitly:

===============  =========================================================
``train``        fits the scaler and the logistic-regression head.
``cal``          fits the **calibrator**. Disjoint from train, because a
                 classifier's in-sample probabilities are wildly
                 over-confident and a calibrator fitted on them learns to
                 undo nothing.
``conf``         fits the **conformal quantiles**. Disjoint from cal,
                 because reusing the calibration split would break the
                 exchangeability the coverage guarantee rests on -- the
                 conformal scores would be computed from a calibrator that
                 had already seen those exact points.
``test``         touched once, at the end.
===============  =========================================================

Reusing one split for two of these is the standard way to publish a
coverage number that does not hold at deployment. :meth:`DeepfakeDetector.fit`
enforces the separation rather than trusting the caller.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .calibration import build_calibrator, calibration_report
from .conformal import LABELS, build_conformal, coverage_report

__all__ = ["DeepfakeDetector", "DetectorConfig", "Verdict", "split_indices"]


@dataclass
class DetectorConfig:
    backend: str = "forensic"
    patch_size: int = 128
    calibrator: str = "auto"
    conformal: str = "mondrian"
    alpha: float = 0.10
    C: float = 1.0
    class_weight: str | None = "balanced"
    max_iter: int = 2000
    seed: int = 0


@dataclass
class Verdict:
    """What the detector actually returns for one image."""

    verdict: str                 # "fake" | "real" | "uncertain" | "out-of-distribution"
    p_fake: float                # calibrated P(fake)
    p_fake_uncalibrated: float
    prediction_set: list[str]
    abstain: bool
    out_of_distribution: bool
    alpha: float
    p_values: dict[str, float] = field(default_factory=dict)
    credibility: float = 0.0
    confidence: float = 0.0
    top_evidence: list[tuple[str, float]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        pct = 100 * self.p_fake
        head = {
            "fake": f"SYNTHETIC  (calibrated P(fake) = {pct:.1f}%)",
            "real": f"AUTHENTIC  (calibrated P(fake) = {pct:.1f}%)",
            "uncertain": f"UNCERTAIN  (calibrated P(fake) = {pct:.1f}%)",
            "out-of-distribution": f"OUT OF DISTRIBUTION  (calibrated P(fake) = {pct:.1f}%)",
        }[self.verdict]
        lines = [
            head,
            f"  {int((1 - self.alpha) * 100)}% conformal set : "
            f"{{{', '.join(self.prediction_set) or '∅'}}}",
            f"  conformal p-values     : "
            + ", ".join(f"{k}={v:.3f}" for k, v in self.p_values.items()),
            f"  credibility / confidence: {self.credibility:.3f} / {self.confidence:.3f}",
        ]
        if self.verdict == "uncertain":
            lines.append(
                "  -> The evidence does not separate the two classes at this error "
                "rate. Do not treat this as 'real'."
            )
        if self.verdict == "out-of-distribution":
            lines.append(
                "  -> Atypical for BOTH classes: likely a generator or capture "
                "pipeline unlike anything in calibration. Refer to a human."
            )
        if self.top_evidence:
            lines.append("  strongest features:")
            for nm, contrib in self.top_evidence:
                arrow = "fake" if contrib > 0 else "real"
                lines.append(f"    {nm:<26s} {contrib:+.3f}  -> {arrow}")
        return "\n".join(lines)


def split_indices(
    n: int,
    groups: np.ndarray | None = None,
    fractions: tuple[float, float, float, float] = (0.5, 0.2, 0.2, 0.1),
    seed: int = 0,
):
    """Split into (train, cal, conf, test).

    If ``groups`` is given the split is made at the group level, so no source
    photo / generator appears in more than one split.
    """
    rng = np.random.default_rng(seed)
    fr = np.asarray(fractions, dtype=float)
    fr = fr / fr.sum()

    if groups is None:
        idx = rng.permutation(n)
        cuts = (np.cumsum(fr)[:-1] * n).astype(int)
        return tuple(np.sort(a) for a in np.split(idx, cuts))

    groups = np.asarray(groups)
    uniq = rng.permutation(np.unique(groups))
    if len(uniq) < 4:
        raise ValueError(
            f"group-wise splitting needs >= 4 groups, got {len(uniq)}. "
            "Use leave-one-group-out cross-validation instead (see evaluate.py)."
        )
    cuts = (np.cumsum(fr)[:-1] * len(uniq)).astype(int)
    cuts = np.clip(cuts, np.arange(1, 4), len(uniq) - (3 - np.arange(3)))
    parts = np.split(uniq, cuts)
    return tuple(np.sort(np.flatnonzero(np.isin(groups, p))) for p in parts)


class DeepfakeDetector:
    """Calibrated, conformalised real-vs-synthetic image detector."""

    def __init__(self, config: DetectorConfig | None = None):
        self.config = config or DetectorConfig()
        self.scaler: StandardScaler | None = None
        self.clf: LogisticRegression | None = None
        self.calibrator = None
        self.conformal = None
        self.feature_names_: list[str] = []
        self.metrics_: dict = {}

    # -- features ----------------------------------------------------------- #
    def _extractor(self):
        from .features.backbone import build_extractor

        return build_extractor(self.config.backend, patch_size=self.config.patch_size)

    def extract(self, images, progress: bool = False) -> np.ndarray:
        return np.asarray(self._extractor()(images, progress=progress), dtype=np.float64)

    def _names(self, d: int) -> list[str]:
        if self.config.backend == "forensic":
            from .features.forensic import feature_names

            nm = feature_names(self.config.patch_size)
            if len(nm) == d:
                return nm
        return [f"f{i:04d}" for i in range(d)]

    # -- fitting ------------------------------------------------------------ #
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
        X_conf: np.ndarray | None = None,
        y_conf: np.ndarray | None = None,
        verbose: bool = True,
    ) -> "DeepfakeDetector":
        """Fit head on train, calibrator on cal, conformal quantiles on conf.

        If ``X_conf`` is omitted the calibration split is *halved* and the
        second half used for conformal, rather than silently reusing it.
        """
        cfg = self.config
        y_train = np.asarray(y_train).astype(int)
        y_cal = np.asarray(y_cal).astype(int)

        if X_conf is None:
            rng = np.random.default_rng(cfg.seed)
            perm = rng.permutation(len(y_cal))
            half = len(perm) // 2
            a, b = perm[:half], perm[half:]
            X_conf, y_conf = X_cal[b], y_cal[b]
            X_cal, y_cal = X_cal[a], y_cal[a]
            if verbose:
                print(
                    f"  no conformal split supplied -> halving calibration set "
                    f"({len(y_cal)} cal / {len(y_conf)} conf)"
                )
        y_conf = np.asarray(y_conf).astype(int)

        self.feature_names_ = self._names(X_train.shape[1])

        self.scaler = StandardScaler().fit(X_train)
        self.clf = LogisticRegression(
            C=cfg.C,
            class_weight=cfg.class_weight,
            max_iter=cfg.max_iter,
            random_state=cfg.seed,
        ).fit(self.scaler.transform(X_train), y_train)

        p_cal_raw = self._raw_proba(X_cal)
        self.calibrator = build_calibrator(cfg.calibrator).fit(p_cal_raw, y_cal)

        p_conf = self.predict_proba(X_conf)
        self.conformal = build_conformal(cfg.conformal, cfg.alpha).fit(p_conf, y_conf)

        self.metrics_["calibration_before"] = calibration_report(p_cal_raw, y_cal)
        self.metrics_["calibration_after"] = calibration_report(
            self.calibrator.transform(p_cal_raw), y_cal
        )
        if verbose:
            print(f"  calibrator: {self.calibrator!r}")
            print(
                f"  ECE on calibration split: "
                f"{self.metrics_['calibration_before']['ece']:.4f} -> "
                f"{self.metrics_['calibration_after']['ece']:.4f}"
            )
        return self

    def recalibrate(
        self,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
        X_conf: np.ndarray,
        y_conf: np.ndarray,
    ) -> "DeepfakeDetector":
        """Refit only the calibrator and the conformal quantiles; keep the classifier.

        This is the cheap response to a known deployment shift (a platform
        that re-compresses everything, say): label a few hundred images that
        went through the same pipeline and recalibrate, without retraining.
        It restores *validity* when the shift is stationary, but it cannot
        restore *discrimination*: if the features stopped separating the
        classes, the recalibrated model says so honestly with wider sets.
        """
        if self.clf is None:
            raise RuntimeError("detector is not fitted")
        cfg = self.config
        y_cal = np.asarray(y_cal).astype(int)
        y_conf = np.asarray(y_conf).astype(int)
        p_cal_raw = self._raw_proba(X_cal)
        self.calibrator = build_calibrator(cfg.calibrator).fit(p_cal_raw, y_cal)
        self.conformal = build_conformal(cfg.conformal, cfg.alpha).fit(
            self.predict_proba(X_conf), y_conf
        )
        return self

    # -- prediction --------------------------------------------------------- #
    def _raw_proba(self, X: np.ndarray) -> np.ndarray:
        if self.clf is None or self.scaler is None:
            raise RuntimeError("detector is not fitted")
        return self.clf.predict_proba(self.scaler.transform(np.asarray(X)))[:, 1]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Calibrated P(fake) for a feature matrix."""
        p = self._raw_proba(X)
        return self.calibrator.transform(p) if self.calibrator is not None else p

    def _evidence(self, X_row: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
        """Per-feature contribution to the decision logit (coef x z-score)."""
        if self.clf is None or self.scaler is None:
            return []
        z = self.scaler.transform(X_row.reshape(1, -1))[0]
        contrib = self.clf.coef_[0] * z
        order = np.argsort(-np.abs(contrib))[:k]
        return [(self.feature_names_[i], float(contrib[i])) for i in order]

    def report(
        self, X: np.ndarray, alpha: float | None = None, explain: bool = True
    ) -> list[Verdict]:
        """Full uncertainty-aware verdicts for a feature matrix."""
        X = np.atleast_2d(np.asarray(X))
        raw = self._raw_proba(X)
        p = self.predict_proba(X)
        a = self.config.alpha if alpha is None else float(alpha)
        cres = self.conformal.predict(p, a) if self.conformal is not None else None

        out = []
        for i in range(len(p)):
            if cres is None:
                verdict = LABELS[int(p[i] >= 0.5)]
                out.append(
                    Verdict(
                        verdict=verdict,
                        p_fake=float(p[i]),
                        p_fake_uncalibrated=float(raw[i]),
                        prediction_set=[verdict],
                        abstain=False,
                        out_of_distribution=False,
                        alpha=a,
                        top_evidence=self._evidence(X[i]) if explain else [],
                    )
                )
                continue
            r = cres[i]
            if r.out_of_distribution:
                verdict = "out-of-distribution"
            elif r.abstain:
                verdict = "uncertain"
            else:
                verdict = r.prediction_set[0]
            out.append(
                Verdict(
                    verdict=verdict,
                    p_fake=float(p[i]),
                    p_fake_uncalibrated=float(raw[i]),
                    prediction_set=r.prediction_set,
                    abstain=r.abstain,
                    out_of_distribution=r.out_of_distribution,
                    alpha=a,
                    p_values=r.p_values,
                    credibility=r.credibility,
                    confidence=r.confidence,
                    top_evidence=self._evidence(X[i]) if explain else [],
                )
            )
        return out

    def report_images(self, images, alpha: float | None = None) -> list[Verdict]:
        return self.report(self.extract(images), alpha=alpha)

    # -- evaluation --------------------------------------------------------- #
    def evaluate(self, X_test, y_test, alphas=(0.05, 0.10, 0.20)) -> dict:
        from .evaluate import discrimination_metrics

        y = np.asarray(y_test).astype(int)
        raw = self._raw_proba(X_test)
        p = self.predict_proba(X_test)

        res = {
            "discrimination": discrimination_metrics(p, y),
            "calibration_uncalibrated": calibration_report(raw, y),
            "calibration_calibrated": calibration_report(p, y),
            "conformal": {},
        }
        if self.conformal is not None:
            for a in alphas:
                res["conformal"][f"alpha={a:g}"] = coverage_report(
                    self.conformal, p, y, alpha=a
                )
        return res

    # -- persistence -------------------------------------------------------- #
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        meta = path.with_suffix(".json")
        with open(meta, "w") as fh:
            json.dump(
                {"config": asdict(self.config), "metrics": self.metrics_},
                fh,
                indent=2,
                default=float,
            )

    @staticmethod
    def load(path: str | Path) -> "DeepfakeDetector":
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, DeepfakeDetector):
            raise TypeError(f"{path} does not contain a DeepfakeDetector")
        return obj
