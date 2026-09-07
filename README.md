# Calibrated deepfake detection with conformal prediction sets

A synthetic-image detector that reports **how much to trust its own verdict**, and
is evaluated on whether that self-assessment is actually true.

Most detectors return a label, or a softmax score that looks like a probability
and is not one. This one returns three things:

1. a **calibrated probability** — when it says 80%, roughly 80% of those images
   really are synthetic;
2. a **conformal prediction set** at a chosen error rate — which can be
   `{fake}`, `{real}`, `{real, fake}` ("I cannot separate these at this error
   rate"), or `∅` ("this looks like nothing in my calibration data");
3. the **features driving the decision**, so the call is auditable.

```
$ dfdetect predict --model artifacts/demo_model.pkl suspicious.jpg

suspicious.jpg
SYNTHETIC  (calibrated P(fake) = 58.4%)
  90% conformal set : {fake}
  conformal p-values     : real=0.017, fake=0.492
  credibility / confidence: 0.492 / 0.983
  strongest features:
    luma_mean                  -1.818  -> real
    res_acf_v2                 +0.812  -> fake
    spec_tail_residual_std     -0.630  -> real
    res_corr_rb                +0.540  -> fake
    lap_std                    +0.472  -> fake
```

---

## Quick start

```bash
pip install -r requirements.txt
pip install -e .

dfdetect demo            # full pipeline + evaluation on the bundled corpus
dfdetect backends        # which feature backends this environment supports
pytest tests/ -q         # 60 tests, mostly checking the uncertainty math
```

`dfdetect demo` runs in a couple of minutes on CPU and writes plots and a JSON
report to `reports/`.

To train on your own data:

```bash
dfdetect train --real-dir data/real --fake-dir data/fake --out artifacts/model.pkl
dfdetect predict --model artifacts/model.pkl image1.jpg image2.png
```

`scripts/download_data.py --list` points at public real/fake corpora.

---

## What the demo actually shows

The bundled corpus is real camera patches (the photographs shipped with
`scikit-image` — a DSLR, a telescope, a fundus camera, a microscope) paired with
**simulated** generator artifacts: up-convolution, high-frequency suppression,
correlated channel-coupled grain. Both classes then get identical randomised
JPEG and brightness jitter, so the classifier cannot solve the task by detecting
the compression.

> **These numbers validate the pipeline, not the model.** A detector trained on
> simulated artifacts tells you the feature extractor, calibrator and conformal
> layer are wired up correctly. It does not tell you how this performs on
> StyleGAN3 or Midjourney. Point `dfdetect train` at a real corpus for that.

Evaluation is **leave-one-source-out**: every fold tests on a photograph the
model has never seen. A random split over patches of the same photo would put
crops of one image in both train and test, and the resulting accuracy would be
memorised sensor noise.

### Headline results (8 folds, forensic backend)

| | |
|---|---|
| AUROC | 0.871 ± 0.153 |
| Accuracy | 0.802 ± 0.187 |
| ECE, uncalibrated → calibrated | 0.230 → 0.135 |
| Brier | 0.150 |
| Conformal coverage @ target 0.90 | 0.897 marginal (0.872 real / 0.921 fake) |
| Abstention rate @ 0.90 | 40% |
| Accuracy on the 60% it decides | 0.862 |

### Three findings worth the space

**1. The raw classifier is badly over-confident, and calibration is not
optional.** Uncalibrated, the model assigns P(fake) ≈ 1.0 to a bin where only
77% are actually fake, and P(fake) ≈ 0.8 to a bin that is 12% fake — the
reliability curve is not merely off, it is locally *inverted*. Post-hoc
calibration cuts ECE roughly in half.

![reliability](reports/reliability.png)

**2. Which calibrator wins is data-dependent, so the code picks empirically.**
On this corpus:

| calibrator | ECE | adaptive ECE | Brier | NLL |
|---|---|---|---|---|
| uncalibrated | 0.218 | 0.205 | 0.211 | 1.106 |
| temperature | 0.128 | 0.128 | 0.171 | 0.519 |
| Platt | 0.114 | 0.100 | 0.159 | 0.489 |
| **isotonic** | **0.037** | **0.032** | **0.145** | **0.457** |

Temperature scaling is the usual default and it is beaten here by a factor of
three. The reason is visible in the plot: the miscalibration is not sigmoidal,
and a single monotone parameter fitted by NLL cannot repair a shape it cannot
represent. `--calibrator auto` (the default) selects by held-out ECE using
repeated splits *inside* the calibration set, and includes `identity` so that
"leave it alone" can win.

**3. The conformal guarantee holds under exchangeability and visibly degrades
under domain shift — and the abstention mechanism is what absorbs the
difference.** Per fold, at target coverage 0.90:

| held-out source | AUROC | accuracy | abstain | coverage | accuracy when it decides |
|---|---|---|---|---|---|
| astronaut | 0.841 | 0.812 | 0.525 | 0.925 | 0.842 |
| cat | 1.000 | 1.000 | 0.472 | 0.972 | 0.947 |
| chelsea | 0.960 | 0.917 | 0.333 | 0.972 | 0.958 |
| coffee | 0.918 | 0.838 | 0.000 | **0.775** | 0.827 |
| rocket | 0.946 | 0.912 | 0.537 | 0.988 | 0.973 |
| retina | 0.531 | 0.528 | 0.264 | **0.667** | 0.547 |
| hubble | 0.800 | **0.500** | 0.700 | 1.000 | **1.000** |
| immunohistochemistry | 0.975 | 0.912 | 0.375 | 0.875 | 0.800 |

The `hubble` row is the argument for the whole project in one line: the plain
argmax verdict is a **coin flip** (accuracy 0.500) on this unseen source, but
the uncertainty layer notices, abstains on 70% of it, and is **100% correct on
the 30% it commits to**. A black-box detector would have returned confident
nonsense.

The `retina` row is the honest counterweight: a fundus camera is far enough
outside the calibration distribution that the conformal layer is fooled too,
and coverage collapses to 0.667 against a 0.90 target. Conformal prediction
guarantees coverage *given exchangeability between calibration and test*. A
genuine domain shift violates that assumption, and no amount of conformal
machinery repairs it. Averaged over sources the guarantee holds; conditional on
a particular source it can fail badly. That gap between marginal and
conditional validity is the main thing to keep in mind when reading any
conformal result, including this one.

![coverage](reports/conformal_coverage.png)

The left panel shows both regimes averaged over 25 repeated splits. Under a
random (exchangeable) split, empirical coverage sits at or above target
everywhere. Under a group-wise split it also stays above target *on average* —
but it pays for the shift with visibly wider prediction sets (right panel),
i.e. more abstention, which is the correct way to spend the uncertainty budget.

**Confidence also ranks errors usefully.** Restricting to the most confident
20% of images drops the error rate from 20% to about 8%:

![risk-coverage](reports/risk_coverage.png)

---

## Why these features

The forensic backend uses no pretrained weights and no downloads — 76 features
computed with numpy/scipy, targeting the *physical* difference between a
photograph and a render rather than its content:

- **Azimuthally-averaged power spectrum** (24 radial bins + shape statistics).
  Up-sampling layers in GAN and diffusion decoders leave a signature in the
  high-frequency tail. Real captures decay along a fairly clean power law;
  generated images are deficient, or show periodic checkerboard peaks. This is
  the single strongest family here, and it is directly visible in the data:

  ![spectra](reports/spectra.png)

- **Noise-residual statistics.** Real sensor noise is high-frequency, near-white
  and weakly correlated across R/G/B. Generator "grain" is smooth and
  channel-coupled. Captured via residual moments, cross-channel correlation and
  lag-1/2 autocorrelation (a whiteness test).
- **Sub-lattice energy ratios**, probing demosaicing and up-sampling structure.
- **Block artifacts** at periods 8 (JPEG), 4 and 2 (up-convolution checkerboard).
- **Local-contrast and clipping statistics.** Real photographs clip highlights
  far more often than generated ones do.

A frozen deep backbone is usually stronger for *cross-generator* transfer, where
low-level cues get wiped out by recompression and resizing. That path is
implemented but optional:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
dfdetect train --backend resnet50 ...
pip install open_clip_torch
dfdetect train --backend clip ...     # linear probe on CLIP features
```

---

## Design decisions that matter

**Four disjoint splits, not two.** `train` fits the classifier, `cal` fits the
calibrator, `conf` fits the conformal quantiles, `test` is touched once.
Fitting a calibrator on the classifier's own training predictions produces a
reliability plot that lies, because in-sample probabilities are already
over-confident in a way that does not reproduce out of sample. Reusing the
calibration split for the conformal quantiles breaks the exchangeability the
coverage guarantee rests on. `DeepfakeDetector.fit` enforces the separation
rather than trusting the caller — omit `X_conf` and it halves the calibration
set instead of silently reusing it.

**Group-wise splitting by default.** `fake/stylegan2/...`, `fake/sdxl/...`,
`real/ffhq/...` — subdirectories become group ids, and splits are made at the
group level so the test set contains generators the model never trained on.
Within-generator scores routinely exceed 0.99 AUROC and mean nothing.

**Mondrian (class-conditional) conformal by default.** Split conformal
guarantees coverage only *on average across classes*, which lets it silently
under-cover the rare, hard class — exactly the fakes you care about — while
over-covering the easy majority. Mondrian pins each class to the target
separately. `tests/test_conformal.py` contains a simulation demonstrating the
difference under asymmetric class difficulty.

**Empty prediction sets are a feature.** When a sample is atypical for *both*
classes, the honest output is not a guess but "I have never seen anything like
this". That is the signal you want when a new generator appears.

**ECE is reported three ways with a bootstrap interval.** Equal-width binned ECE
is positively biased and the bias grows as bins empty out, so equal-mass
("adaptive") ECE and top-label-confidence ECE are reported alongside it, plus
the Murphy decomposition of the Brier score into reliability / resolution /
uncertainty. One caveat is worth stating: because ECE is an average of absolute
values, its percentile bootstrap interval can sit slightly *above* the point
estimate for a well-calibrated model. That is the bias showing, not a bug — read
the interval as "how much of this ECE is noise".

---

## Layout

```
src/dfdetect/
  calibration.py     temperature / Platt / isotonic / auto; ECE, MCE, Brier
                     decomposition, NLL, reliability curves, bootstrap CIs
  conformal.py       split + Mondrian conformal, prediction sets, p-values,
                     coverage and risk-coverage evaluation
  model.py           DeepfakeDetector: features -> LR -> calibrator -> conformal
  evaluate.py        metrics, leave-one-group-out protocol, plots, reports
  cli.py             demo / train / evaluate / predict / backends
  features/
    forensic.py      76 hand-crafted forensic features (numpy/scipy only)
    backbone.py      optional frozen ResNet-50 / CLIP embeddings
  data/
    demo.py          bundled source-tagged corpus
    synth.py         generator-artifact simulator
    loaders.py       real/ + fake/ folder datasets with group ids
tests/               60 tests: calibration math, conformal coverage, pipeline
scripts/             dataset download helper
```

## Limitations

- The bundled corpus is simulated artifacts and only eight source photographs.
  Treat every number above as a pipeline check, not a benchmark result.
- The forensic features are low-level and therefore fragile to aggressive
  re-compression, resizing and screenshotting — the operations that social media
  applies to everything. The CLIP backbone is the better starting point for that
  setting.
- Only whole-image classification. No face detection, no localisation of the
  manipulated region, no video or temporal consistency.
- The conformal guarantee is marginal, and conditional on exchangeability. The
  `retina` fold above is a worked example of it failing; treat deployment on a
  new generator as exactly that situation until you have recalibrated on it.

## References

- Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017.
- Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction*, 2021.
- Vovk, Gammerman & Shafer, *Algorithmic Learning in a Random World*, 2005.
- Sadinle, Lei & Wasserman, *Least Ambiguous Set-Valued Classifiers*, JASA 2019.
- Durall, Keuper & Keuper, *Watch your Up-Convolution*, CVPR 2020.
- Wang et al., *CNN-generated images are surprisingly easy to spot*, CVPR 2020.
- Ojha, Li & Lee, *Towards Universal Fake Image Detectors*, CVPR 2023.
- Zhang, Karaman & Chang, *Detecting and Simulating Artifacts in GAN Fake
  Images*, WIFS 2019.
