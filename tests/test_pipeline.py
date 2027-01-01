"""Feature-extractor, data and end-to-end pipeline tests."""

import numpy as np
import pytest

from dfdetect.data.demo import build_demo_corpus
from dfdetect.data.synth import apply_shared_nuisance, synthesize_fake
from dfdetect.features.forensic import (
    batch_forensic_features,
    feature_names,
    forensic_features,
    radial_power_spectrum,
)
from dfdetect.model import DeepfakeDetector, DetectorConfig, split_indices


@pytest.fixture(scope="module")
def corpus():
    return build_demo_corpus(patch_size=128, stride=128, max_per_source=8, seed=0)


@pytest.fixture(scope="module")
def features(corpus):
    return batch_forensic_features(corpus.images)


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #
def test_feature_vector_matches_declared_names():
    img = (np.random.default_rng(0).random((200, 200, 3)) * 255).astype(np.uint8)
    assert forensic_features(img).shape[0] == len(feature_names())


def test_features_are_finite_for_pathological_inputs():
    cases = [
        np.zeros((150, 150, 3), dtype=np.uint8),          # pure black
        np.full((150, 150, 3), 255, dtype=np.uint8),      # pure white
        np.zeros((40, 40, 3), dtype=np.uint8),            # smaller than patch
        np.tile(np.arange(150, dtype=np.uint8), (150, 1))[..., None].repeat(3, 2),
    ]
    for img in cases:
        v = forensic_features(img)
        assert np.all(np.isfinite(v)), "non-finite feature on degenerate input"


def test_features_accept_grayscale_and_rgba():
    rng = np.random.default_rng(1)
    gray = (rng.random((150, 150)) * 255).astype(np.uint8)
    rgba = (rng.random((150, 150, 4)) * 255).astype(np.uint8)
    assert forensic_features(gray).shape == forensic_features(rgba).shape


def test_features_are_deterministic():
    img = (np.random.default_rng(2).random((160, 160, 3)) * 255).astype(np.uint8)
    assert np.array_equal(forensic_features(img), forensic_features(img))


def test_radial_spectrum_starts_at_zero_and_decays_for_natural_images():
    from skimage import data

    prof = radial_power_spectrum(data.camera().astype(np.float64) / 255.0)
    assert prof[0] == pytest.approx(0.0, abs=1e-9)
    assert prof[-1] < prof[0]  # power falls off with frequency


def test_synthetic_images_lose_high_frequency_energy():
    """The simulator must actually produce the artifact it claims to."""
    from skimage import data

    rng = np.random.default_rng(3)
    real = data.astronaut()[:256, :256]
    fake = synthesize_fake(real, rng)
    gr = real.mean(2) / 255.0
    gf = fake.mean(2) / 255.0
    assert radial_power_spectrum(gf)[-1] < radial_power_spectrum(gr)[-1]


def test_shared_nuisance_preserves_shape_and_dtype():
    rng = np.random.default_rng(4)
    img = (rng.random((128, 128, 3)) * 255).astype(np.uint8)
    out = apply_shared_nuisance(img, rng)
    assert out.shape == img.shape and out.dtype == np.uint8


# --------------------------------------------------------------------------- #
# corpus
# --------------------------------------------------------------------------- #
def test_corpus_is_balanced_and_source_tagged(corpus):
    assert len(corpus) > 20
    n_real = int((corpus.labels == 0).sum())
    n_fake = int((corpus.labels == 1).sum())
    assert n_real == n_fake, "each real patch must have exactly one fake counterpart"
    assert len(corpus.sources) == len(corpus)
    assert len(np.unique(corpus.sources)) >= 4


def test_every_source_contains_both_classes(corpus):
    for s in np.unique(corpus.sources):
        m = corpus.sources == s
        assert set(corpus.labels[m]) == {0, 1}


def test_corpus_is_reproducible():
    a = build_demo_corpus(stride=128, max_per_source=4, seed=7)
    b = build_demo_corpus(stride=128, max_per_source=4, seed=7)
    assert np.array_equal(a.labels, b.labels)
    assert np.array_equal(a.images[0], b.images[0])


# --------------------------------------------------------------------------- #
# splitting
# --------------------------------------------------------------------------- #
def test_group_split_never_leaks_a_source_across_splits(corpus):
    parts = split_indices(len(corpus), corpus.sources, seed=0)
    seen = [set(corpus.sources[p]) for p in parts]
    for i in range(len(seen)):
        for j in range(i + 1, len(seen)):
            assert not (seen[i] & seen[j]), "source leaked between splits"


def test_split_indices_partition_everything(corpus):
    parts = split_indices(len(corpus), None, seed=0)
    allidx = np.sort(np.concatenate(parts))
    assert np.array_equal(allidx, np.arange(len(corpus)))


def test_group_split_requires_enough_groups():
    with pytest.raises(ValueError):
        split_indices(100, np.repeat(np.arange(3), 34)[:100])


# --------------------------------------------------------------------------- #
# end-to-end
# --------------------------------------------------------------------------- #
def test_detector_trains_and_reports(corpus, features):
    tr, cal, conf, te = split_indices(len(corpus), corpus.sources, seed=0)
    det = DeepfakeDetector(DetectorConfig(alpha=0.1)).fit(
        features[tr], corpus.labels[tr],
        features[cal], corpus.labels[cal],
        features[conf], corpus.labels[conf],
        verbose=False,
    )
    verdicts = det.report(features[te])
    assert len(verdicts) == len(te)
    for v in verdicts:
        assert v.verdict in {"real", "fake", "uncertain", "out-of-distribution"}
        assert 0.0 < v.p_fake < 1.0
        assert set(v.prediction_set) <= {"real", "fake"}
        assert len(v.top_evidence) > 0
        assert str(v)  # __str__ must not raise


def test_detector_learns_something_above_chance(corpus, features):
    tr, cal, conf, te = split_indices(len(corpus), corpus.sources, seed=0)
    det = DeepfakeDetector(DetectorConfig()).fit(
        features[tr], corpus.labels[tr], features[cal], corpus.labels[cal],
        features[conf], corpus.labels[conf], verbose=False,
    )
    res = det.evaluate(features[te], corpus.labels[te])
    assert res["discrimination"]["auroc"] > 0.6


# The module fixture is deliberately tiny, so halving its calibration split
# leaves fewer than 10 points of one class and the conformal layer warns about
# it. That warning has its own test in test_conformal.py; here it is noise.
@pytest.mark.filterwarnings("ignore:only .* calibration points:UserWarning")
def test_conformal_split_is_taken_from_cal_when_not_supplied(corpus, features):
    tr, cal, conf, te = split_indices(len(corpus), corpus.sources, seed=0)
    both = np.concatenate([cal, conf])
    det = DeepfakeDetector(DetectorConfig()).fit(
        features[tr], corpus.labels[tr], features[both], corpus.labels[both],
        verbose=False,
    )
    assert det.conformal is not None and det.conformal.fitted_


def test_save_and_load_roundtrip(tmp_path, corpus, features):
    tr, cal, conf, te = split_indices(len(corpus), corpus.sources, seed=0)
    det = DeepfakeDetector(DetectorConfig()).fit(
        features[tr], corpus.labels[tr], features[cal], corpus.labels[cal],
        features[conf], corpus.labels[conf], verbose=False,
    )
    p = tmp_path / "m.pkl"
    det.save(p)
    assert p.exists() and p.with_suffix(".json").exists()
    loaded = DeepfakeDetector.load(p)
    assert np.allclose(det.predict_proba(features[te]), loaded.predict_proba(features[te]))


def test_unfitted_detector_raises(features):
    with pytest.raises(RuntimeError):
        DeepfakeDetector().predict_proba(features[:2])


def test_calibration_actually_changes_the_probabilities(corpus, features):
    tr, cal, conf, te = split_indices(len(corpus), corpus.sources, seed=0)
    det = DeepfakeDetector(DetectorConfig(calibrator="temperature")).fit(
        features[tr], corpus.labels[tr], features[cal], corpus.labels[cal],
        features[conf], corpus.labels[conf], verbose=False,
    )
    raw = det._raw_proba(features[te])
    cal_p = det.predict_proba(features[te])
    assert not np.allclose(raw, cal_p), "temperature scaling had no effect at all"


def test_cli_backends_runs():
    from dfdetect.cli import main

    assert main(["backends"]) == 0
