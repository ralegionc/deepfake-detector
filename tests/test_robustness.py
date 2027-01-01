"""Perturbations, recalibration under shift, and the GenImage subset planner."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from dfdetect.model import DeepfakeDetector, DetectorConfig
from dfdetect.robustness import (
    PERTURBATIONS,
    apply_perturbation,
    downscale,
    evaluate_under_shift,
    jpeg,
    plot_robustness,
    screenshot,
)

ROOT = Path(__file__).resolve().parents[1]


def _photo(seed=0, size=(96, 128)):
    """Smooth-ish random image, so JPEG has something to throw away."""
    from scipy import ndimage

    rng = np.random.default_rng(seed)
    a = ndimage.gaussian_filter(rng.random((*size, 3)), sigma=(2, 2, 0)) * 255
    a += rng.normal(0, 6, a.shape)
    return np.clip(a, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# perturbations
# --------------------------------------------------------------------------- #
def test_jpeg_keeps_shape_and_lower_quality_loses_more():
    img = _photo()
    err = {}
    for q in (95, 75, 30):
        out = jpeg(img, q)
        assert out.shape == img.shape and out.dtype == np.uint8
        err[q] = np.mean((out.astype(float) - img) ** 2)
    assert err[95] < err[75] < err[30]


def test_downscale_halves_size():
    out = downscale(_photo(size=(100, 140)), 0.5)
    assert out.shape == (50, 70, 3)


def test_screenshot_is_reproducible_and_crops():
    img = _photo(size=(200, 200))
    a = screenshot(img, np.random.default_rng(3))
    b = screenshot(img, np.random.default_rng(3))
    c = screenshot(img, np.random.default_rng(4))
    assert np.array_equal(a, b)
    # 0.8 display scale after removing 1-5% from each edge
    assert 0.8 * 0.90 * 200 - 1 <= a.shape[0] <= 0.8 * 0.98 * 200 + 1
    assert a.shape != c.shape or not np.array_equal(a, c)


def test_apply_perturbation_names_and_clean_passthrough():
    imgs = [_photo(i) for i in range(3)]
    assert all(np.array_equal(a, b) for a, b in zip(apply_perturbation("clean", imgs), imgs))
    for name in PERTURBATIONS:
        out = apply_perturbation(name, imgs)
        assert len(out) == 3 and all(o.ndim == 3 for o in out)
    with pytest.raises(KeyError):
        apply_perturbation("nope", imgs)


# --------------------------------------------------------------------------- #
# recalibration under shift
# --------------------------------------------------------------------------- #
def _gauss(n, shift=0.0, scale=1.0, seed=0, d=6):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(0, 1, (n, d)) + 1.2 * y[:, None]
    # A post-processing shift: real images drift toward the fake class and
    # everything gets noisier -- the kind of thing re-compression does.
    X = X + shift * (1 - y)[:, None]
    X = X + rng.normal(0, scale - 1.0, X.shape) if scale > 1 else X
    return X, y


@pytest.fixture(scope="module")
def fitted():
    X, y = _gauss(3000, seed=0)
    cfg = DetectorConfig(calibrator="platt", alpha=0.1, seed=0)
    return DeepfakeDetector(cfg).fit(X[:1500], y[:1500], X[1500:2200], y[1500:2200],
                                     X[2200:], y[2200:], verbose=False)


def test_recalibrate_keeps_classifier_and_restores_coverage(fitted):
    import copy

    Xc, yc = _gauss(1500, shift=0.9, scale=1.5, seed=1)
    Xf, yf = _gauss(1500, shift=0.9, scale=1.5, seed=2)
    Xt, yt = _gauss(4000, shift=0.9, scale=1.5, seed=3)

    res = evaluate_under_shift(fitted, Xt, yt, Xc, yc, Xf, yf, alpha=0.1)
    before, after = res["clean_calibration"], res["recalibrated"]
    # the shift breaks class-conditional coverage for 'real' ...
    assert before["coverage_real"] < 0.85
    # ... and recalibration on shifted data buys it back
    assert after["coverage_real"] >= 0.86 and after["coverage_fake"] >= 0.86
    # recalibration never changes the ranking
    assert after["auroc"] == pytest.approx(before["auroc"])

    det2 = copy.deepcopy(fitted)
    coef = det2.clf.coef_.copy()
    det2.recalibrate(Xc, yc, Xf, yf)
    assert np.array_equal(det2.clf.coef_, coef)


def test_evaluate_under_shift_does_not_mutate_detector(fitted):
    Xt, yt = _gauss(500, shift=0.9, seed=5)
    Xc, yc = _gauss(500, shift=0.9, seed=6)
    cal_before = fitted.calibrator
    p_before = fitted.predict_proba(Xt)
    evaluate_under_shift(fitted, Xt, yt, Xc, yc, Xc, yc)
    assert fitted.calibrator is cal_before
    assert np.array_equal(fitted.predict_proba(Xt), p_before)


def test_evaluate_under_shift_without_recal_data(fitted):
    Xt, yt = _gauss(300, seed=7)
    assert set(evaluate_under_shift(fitted, Xt, yt)) == {"clean_calibration"}


def test_recalibrate_requires_fitted_detector():
    X, y = _gauss(50)
    with pytest.raises(RuntimeError):
        DeepfakeDetector().recalibrate(X, y, X, y)


def test_plot_robustness_writes_png(fitted, tmp_path):
    Xt, yt = _gauss(300, seed=8)
    r = {"clean": evaluate_under_shift(fitted, Xt, yt),
         "shifted": evaluate_under_shift(fitted, Xt, yt, Xt, yt, Xt, yt)}
    out = plot_robustness({"a": r, "b": r}, tmp_path / "rob.png")
    assert out.exists() and out.stat().st_size > 1000


# --------------------------------------------------------------------------- #
# GenImage subset planner
# --------------------------------------------------------------------------- #
def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_plan_subset_pairs_disjoint_real_slices_with_generators():
    prep = _load_script("prepare_genimage")
    names = (["Nature/"] + [f"Nature/r{i}.JPEG" for i in range(50)]
             + [f"ADM/a{i}.jpg" for i in range(30)]
             + [f"BigGAN/b{i}.jpg" for i in range(30)]
             + ["nature_metadata.csv"])
    plan = prep.plan_subset(names, per_generator=10, seed=0)
    for g in ("ADM", "BigGAN"):
        fakes = [n for n, c, gg in plan if gg == g and c == "fake"]
        reals = [n for n, c, gg in plan if gg == g and c == "real"]
        assert len(fakes) == 10 and all(n.startswith(f"{g}/") for n in fakes)
        assert len(reals) == 10 and all(n.startswith("Nature/") for n in reals)
    reals = [n for n, c, _ in plan if c == "real"]
    assert len(reals) == len(set(reals)), "a real photo was assigned to two generators"
    assert plan == prep.plan_subset(names, per_generator=10, seed=0)


def test_plan_subset_shrinks_real_slices_when_pool_is_small():
    prep = _load_script("prepare_genimage")
    names = ([f"Nature/r{i}.JPEG" for i in range(9)]
             + [f"G{k}/x{i}.jpg" for k in range(3) for i in range(20)])
    plan = prep.plan_subset(names, per_generator=10, seed=1)
    assert sum(c == "real" for _, c, _ in plan) == 9
    assert sum(c == "fake" for _, c, _ in plan) == 30


def test_plan_subset_requires_real_dir():
    prep = _load_script("prepare_genimage")
    with pytest.raises(ValueError):
        prep.plan_subset(["ADM/a.jpg"], per_generator=1)


def test_normalize_resolution_gives_fixed_square_for_any_input():
    from dfdetect.robustness import normalize_resolution

    for size in ((128, 128), (500, 375), (90, 300), (1024, 1024)):
        out = normalize_resolution(_photo(size=size), 256, 95)
        assert out.shape == (256, 256, 3)
    assert apply_perturbation("normalized_256", [_photo()])[0].shape == (256, 256, 3)


def test_download_data_lists_genimage_and_refuses_to_fetch_it(capsys):
    dl = _load_script("download_data")
    assert dl.cmd_list() == 0
    assert "cartografia/unbiased-tiny-genimage" in capsys.readouterr().out
    assert dl.cmd_download("genimage-tiny", Path("unused"), None) == 2
    assert "prepare_genimage.py" in capsys.readouterr().err
