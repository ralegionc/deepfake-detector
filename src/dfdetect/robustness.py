"""Post-processing perturbations and evaluation under distribution shift.

A detector that only works on pristine files is not much use: almost every
image a person actually needs to check has been re-compressed, resized or
screenshotted on its way to them. This module provides deterministic versions
of those operations and an evaluation that answers two separate questions for
each one:

1. **Does the classifier still rank fakes above reals?** (AUROC on perturbed
   test images, with the model and calibration fitted on clean images.)
2. **Does the uncertainty layer still tell the truth?** Conformal coverage is
   guaranteed only when calibration and test data are exchangeable. A
   perturbation applied at test time breaks that. We report coverage with the
   clean calibration, and again after refitting only the calibrator and the
   conformal quantiles on perturbed calibration images
   (:meth:`DeepfakeDetector.recalibrate`). The classifier itself is untouched,
   so the second number isolates what recalibration alone can buy back.
"""

from __future__ import annotations

import io
from typing import Callable

import numpy as np

__all__ = [
    "jpeg",
    "downscale",
    "screenshot",
    "PERTURBATIONS",
    "PREPROCESSING",
    "normalize_resolution",
    "apply_perturbation",
    "evaluate_under_shift",
    "plot_robustness",
]


def _pil(img: np.ndarray):
    from PIL import Image

    return Image.fromarray(np.asarray(img, dtype=np.uint8)).convert("RGB")


def _arr(im) -> np.ndarray:
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    """Re-encode as baseline JPEG at ``quality`` (4:2:0 chroma, PIL default)."""
    buf = io.BytesIO()
    _pil(img).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    from PIL import Image

    with Image.open(buf) as im:
        return _arr(im)


def downscale(img: np.ndarray, factor: float) -> np.ndarray:
    """Resize by ``factor`` with bicubic resampling (no re-compression)."""
    from PIL import Image

    im = _pil(img)
    w, h = im.size
    size = (max(8, round(w * factor)), max(8, round(h * factor)))
    return _arr(im.resize(size, Image.BICUBIC))


def screenshot(
    img: np.ndarray,
    rng: np.random.Generator | None = None,
    scale: float = 0.8,
    max_crop: float = 0.05,
    quality: int = 80,
) -> np.ndarray:
    """A screenshot-and-share pipeline: slight crop, display resize, re-compress.

    Crops a random 1% to ``max_crop`` off each edge (a screenshot never lines
    up with the image border), resamples by ``scale`` with bilinear filtering
    (the display scaling), then saves as JPEG at ``quality`` (the messaging
    app). ``rng`` makes the crop reproducible.
    """
    from PIL import Image

    rng = rng or np.random.default_rng(0)
    im = _pil(img)
    w, h = im.size
    lo = 0.01
    l, t, r, b = (rng.uniform(lo, max_crop) for _ in range(4))
    box = (int(l * w), int(t * h), w - int(r * w), h - int(b * h))
    im = im.crop(box)
    w, h = im.size
    im = im.resize((max(8, round(w * scale)), max(8, round(h * scale))), Image.BILINEAR)
    return jpeg(_arr(im), quality)


def normalize_resolution(img: np.ndarray, size: int = 256, quality: int = 95) -> np.ndarray:
    """Resize the short side to ``size``, centre-crop ``size x size``, re-save as JPEG.

    Applied to *every* image, real and fake, this is a dataset control rather
    than an attack: it removes image dimensions as a cue (in GenImage every
    generator emits a fixed power-of-two square while real photos do not) and
    puts both classes through the same final resample and encode.
    """
    from PIL import Image

    im = _pil(img)
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - size) // 2, (h - size) // 2
    im = im.crop((left, top, left + size, top + size))
    return jpeg(_arr(im), quality)


# Preprocessing applied to the whole dataset (train and test alike).
PREPROCESSING: dict[str, Callable[[np.ndarray, np.random.Generator], np.ndarray]] = {
    "normalized_256": lambda im, rng: normalize_resolution(im, 256, 95),
}

# name -> function(img, rng) -> img. Order is the order used in reports.
PERTURBATIONS: dict[str, Callable[[np.ndarray, np.random.Generator], np.ndarray]] = {
    "jpeg_q90": lambda im, rng: jpeg(im, 90),
    "jpeg_q75": lambda im, rng: jpeg(im, 75),
    "jpeg_q50": lambda im, rng: jpeg(im, 50),
    "downscale_0.5": lambda im, rng: downscale(im, 0.5),
    "screenshot": lambda im, rng: screenshot(im, rng),
}


def apply_perturbation(name: str, images, seed: int = 0) -> list[np.ndarray]:
    """Apply a named perturbation to every image; image ``i`` gets seed ``seed + i``."""
    if name == "clean":
        return [np.asarray(im, dtype=np.uint8) for im in images]
    table = {**PERTURBATIONS, **PREPROCESSING}
    if name not in table:
        raise KeyError(f"unknown perturbation {name!r}; choose from {list(table)}")
    fn = table[name]
    return [fn(im, np.random.default_rng(seed + i)) for i, im in enumerate(images)]


def _summary(det, X, y, alpha: float) -> dict:
    from .calibration import calibration_report
    from .conformal import coverage_report
    from .evaluate import discrimination_metrics

    p = det.predict_proba(X)
    d = discrimination_metrics(p, y)
    c = calibration_report(p, y, n_boot=0)
    cov = coverage_report(det.conformal, p, y, alpha=alpha)
    return {
        "auroc": d["auroc"],
        "accuracy": d["accuracy"],
        "tpr": d.get("tpr", float("nan")),
        "fpr": d.get("fpr", float("nan")),
        "ece": c["ece"],
        "brier": c["brier"],
        "coverage": cov["empirical_coverage"],
        "coverage_real": cov.get("coverage_real", float("nan")),
        "coverage_fake": cov.get("coverage_fake", float("nan")),
        "avg_set_size": cov["avg_set_size"],
        "frac_abstain": cov["frac_abstain"],
        "frac_empty": cov["frac_empty"],
        "selective_accuracy": cov["selective_accuracy"],
    }


def evaluate_under_shift(
    det,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_cal: np.ndarray | None = None,
    y_cal: np.ndarray | None = None,
    X_conf: np.ndarray | None = None,
    y_conf: np.ndarray | None = None,
    alpha: float = 0.10,
) -> dict:
    """Score a fitted detector on shifted test features, before and after recalibration.

    ``det`` is left unchanged: recalibration happens on a copy. If no shifted
    calibration data is given only the ``clean_calibration`` entry is returned.
    """
    import copy

    out = {"clean_calibration": _summary(det, X_test, y_test, alpha)}
    if X_cal is not None and X_conf is not None:
        det2 = copy.deepcopy(det).recalibrate(X_cal, y_cal, X_conf, y_conf)
        out["recalibrated"] = _summary(det2, X_test, y_test, alpha)
    return out


def plot_robustness(results: dict, path, alpha: float = 0.10):
    """Two panels: AUROC by condition, and conformal coverage by condition.

    ``results`` is ``{backend: {condition: evaluate_under_shift(...)}}``.
    """
    from .evaluate import _mpl

    plt = _mpl()
    backends = list(results)
    conds = list(next(iter(results.values())))
    x = np.arange(len(conds))
    width = 0.8 / max(len(backends), 1)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for i, b in enumerate(backends):
        off = (i - (len(backends) - 1) / 2) * width
        au = [results[b][c]["clean_calibration"]["auroc"] for c in conds]
        bars = ax1.bar(x + off, au, width, label=b)
        col = bars.patches[0].get_facecolor()
        cov0 = [results[b][c]["clean_calibration"]["coverage"] for c in conds]
        cov1 = [results[b][c].get("recalibrated", {}).get("coverage", np.nan) for c in conds]
        ax2.plot(x, cov0, "o-", color=col, label=f"{b}: clean calibration")
        ax2.plot(x, cov1, "s--", color=col, alpha=0.7, label=f"{b}: recalibrated")
        cf0 = [results[b][c]["clean_calibration"]["coverage_fake"] for c in conds]
        cr0 = [results[b][c]["clean_calibration"]["coverage_real"] for c in conds]
        ax3.plot(x, cf0, "o-", color=col, label=f"{b}: class 'fake'")
        ax3.plot(x, cr0, "^:", color=col, alpha=0.7, label=f"{b}: class 'real'")

    ax1.axhline(0.5, color="k", ls=":", lw=1)
    ax1.set_ylim(0.4, 1.0)
    ax1.set_ylabel("AUROC")
    ax1.set_title("Discrimination after post-processing\n(model fitted on clean images)",
                  fontsize=11)
    for ax in (ax2, ax3):
        ax.axhline(1 - alpha, color="k", ls="--", lw=1.2, label=f"target {1 - alpha:.2f}")
        ax.set_ylim(0.0, 1.02)
        ax.set_ylabel("empirical coverage")
    ax2.set_title(f"Conformal coverage at alpha={alpha:g}\n"
                  "clean calibration vs recalibrated on perturbed images", fontsize=11)
    ax3.set_title("Per-class coverage with clean calibration\n"
                  "(where the guarantee actually breaks)", fontsize=11)
    for ax in (ax1, ax2, ax3):
        ax.set_xticks(x)
        ax.set_xticklabels(conds, rotation=25, ha="right", fontsize=8.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    from pathlib import Path

    path = Path(path)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
