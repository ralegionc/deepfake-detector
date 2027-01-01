# Deepfake detector: technical write-up

For a plain-language introduction, start with the [README](../README.md).

A synthetic-image detector that reports **how much to trust its own verdict**, and
is evaluated on whether that self-assessment is actually true.

Most detectors return a label, or a softmax score that looks like a probability
and is not one. This one returns three things:

1. a **calibrated probability**: when it says 80%, roughly 80% of those images
   really are synthetic;
2. a **conformal prediction set** at a chosen error rate, which can be
   `{fake}`, `{real}`, `{real, fake}` ("I cannot separate these at this error
   rate"), or `∅` ("this is atypical for both classes");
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

dfdetect demo            # smoke test: full pipeline on the bundled simulated corpus
dfdetect backends        # which feature backends this environment supports
pytest tests/ -q         # 75 tests, mostly checking the uncertainty math
```

To train on your own data:

```bash
dfdetect train --real-dir data/real --fake-dir data/fake --out artifacts/model.pkl
dfdetect predict --model artifacts/model.pkl image1.jpg image2.png
```

To reproduce the benchmark below (about 1.5 hours on a laptop CPU, most of it
feature extraction, which is cached):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install open_clip_torch
kaggle datasets download cartografia/unbiased-tiny-genimage -p data/utg_zip
python scripts/prepare_genimage.py --zip data/utg_zip/unbiased-tiny-genimage.zip \
    --out data/genimage_tiny --per-generator 800
python scripts/benchmark_genimage.py --data data/genimage_tiny --out reports/genimage
```

---

## Benchmark: Unbiased Tiny GenImage

### Data and protocol

[Unbiased Tiny GenImage](https://www.kaggle.com/datasets/cartografia/unbiased-tiny-genimage)
is a subset of GenImage (Zhu et al., NeurIPS 2023) with images from seven
generators (ADM, BigGAN, GLIDE, Midjourney, Stable Diffusion 1.5, VQDM, Wukong)
and real ImageNet validation photos. Every file, real or fake, is a JPEG at
quality ~96, which removes the best-known shortcut in the original release
(real photos were JPEG, fakes were PNG).

I used 800 fakes per generator and 800 real photos per generator (11,200 images,
balanced). The real pool is shared in the source data, so
`scripts/prepare_genimage.py` deals it into one disjoint slice per generator.
That makes `real/<generator>/` and `fake/<generator>/` one group, so the
existing `leave_one_group_out` protocol can hold out a generator together with
real photos the model has never seen.

Two feature backends, both followed by the same logistic-regression head,
calibrator (`auto`) and Mondrian conformal layer:

- **forensic**: the 76 hand-crafted features, no pretrained weights;
- **clip**: frozen OpenAI CLIP ViT-B/32 image embeddings (512-d), the linear
  probe of Ojha et al. 2023.

Three protocols:

- **in-distribution**: one random split, train / calibrate / conformal / test =
  50 / 15 / 15 / 20 %, all generators on both sides (test n = 2,240);
- **leave-one-generator-out (LOGO)**: seven folds, each testing on a generator
  absent from training, calibration and conformal data (n = 1,600 per fold). The six
  remaining generators are divided two / two / two between training, calibration
  and conformal, so the classifier sees 3,200 images from two generators;
- **robustness**: the in-distribution model scored on post-processed copies of
  the held-out images.

### A shortcut the dataset still contains

Before the results, the finding that changes how to read them. Every generator
emits a fixed power-of-two square (128, 256, 512 or 1024 px), while the ImageNet
photos are around 500 px with varied aspect ratios. A depth-6 decision tree that
sees **only width and height** scores **AUROC 1.000**, in-distribution *and* on
every leave-one-generator-out fold. Neither backend is given the image size, but
both can see its consequences: the forensic features analyse a 128 px centre
crop at native resolution, so a crop of a 1024 px Midjourney image is a much
smoother patch than a crop of a 500 px photo, and CLIP's resize to 224 px leaves
different resampling traces for an upscaled 128 px BigGAN image than for a
downscaled photo.

So every model is reported twice: on the files as distributed ("native"), and
after a **resolution control** that resizes every image, real and fake, to a
256 px short side, centre-crops 256 x 256 and re-saves as JPEG q95. The control
is the number to quote.

### Headline results

| | forensic, native | forensic, controlled | CLIP, native | CLIP, controlled |
|---|---|---|---|---|
| AUROC, in-distribution | 0.958 | 0.828 | 0.987 | 0.960 |
| AUROC, LOGO (mean of 7 folds) | 0.925 | **0.718** | 0.964 | **0.877** |
| AUROC, LOGO worst fold | 0.904 | 0.506 (SD 1.5) | 0.923 | 0.745 (ADM) |
| ECE, LOGO pooled, after calibration | 0.012 | 0.112 | 0.029 | 0.031 |
| Coverage at target 0.90, LOGO mean | 0.902 | 0.960 | 0.900 | 0.895 |
| Coverage at target 0.90, LOGO worst fold | 0.869 | 0.946 | 0.751 | 0.784 |
| Mean set size, LOGO | 1.10 | 1.74 | 1.02 | 1.29 |

![LOGO, native](../reports/genimage/logo.png)
![LOGO, resolution-controlled](../reports/genimage/logo_normalized_256.png)

Per generator, LOGO (AUROC, and coverage at target 0.90):

| held-out generator | forensic native | forensic controlled | CLIP native | CLIP controlled |
|---|---|---|---|---|
| ADM | 0.956 / 0.951 | 0.625 / 0.951 | 0.937 / 0.858 | 0.745 / 0.784 |
| BigGAN | 0.904 / 0.877 | 0.995 / 0.953 | 1.000 / 0.974 | 0.988 / 0.958 |
| Midjourney | 0.918 / 0.896 | 0.657 / 0.963 | 0.969 / 0.909 | 0.933 / 0.951 |
| VQDM | 0.924 / 0.914 | 0.752 / 0.989 | 0.986 / 0.960 | 0.857 / 0.845 |
| GLIDE | 0.937 / 0.899 | 0.914 / 0.946 | 0.995 / 0.956 | 0.973 / 0.963 |
| Stable Diffusion 1.5 | 0.917 / 0.912 | 0.506 / 0.961 | 0.923 / 0.891 | 0.789 / 0.892 |
| Wukong | 0.916 / 0.869 | 0.577 / 0.955 | 0.938 / 0.751 | 0.852 / 0.871 |

### What the numbers say

**1. Most of the forensic backend's cross-generator score was resolution.**
Native, it looks like a solid detector (0.925 LOGO). Controlled, it is near
chance on Stable Diffusion 1.5 (0.506) and Wukong (0.577), the two generators
whose native 512 px size is closest to the real photos (short side 450 to 500 px for 90% of them), so the 256 px normalisation
resamples both classes by nearly the same factor (about 0.5). Those
two folds are the cleanest test in the table, and the hand-crafted features fail
it. BigGAN stays at 0.995 under the control, but that is almost certainly the
control's own 2x upscale of 128 px images rather than a BigGAN artefact, so do
not read it as a success.

**2. CLIP is the better backbone, and it degrades rather than collapses.** It
leads on every protocol, keeps 0.79 to 0.85 on SD 1.5 and Wukong after the
control, and its in-distribution AUROC barely moves (0.987 to 0.960). The
earlier claim that CLIP is the better starting point holds on real
data. Its weakest unseen generator under the control is ADM (0.745).

**3. Calibration works when the classifier still has signal, including on
unseen generators.** Pooled over LOGO folds, ECE drops from 0.080 to 0.012
(forensic) and from 0.121 to 0.029 (CLIP). Raw CLIP probabilities are strongly
*under*-confident at the low end (a predicted P(fake) of 0.1 is fake about 70%
of the time), and a one-parameter temperature fix is enough to repair it.
`auto` picked isotonic for forensic and temperature for CLIP. The exception is
the controlled forensic model, where ECE stays at 0.112 after calibration: a
calibrator fitted on generators the classifier can tell apart cannot know that
the held-out generator looks real to it.

![reliability, LOGO](../reports/genimage/reliability_logo.png)

**4. The conformal guarantee holds on average and fails per generator, which is
exactly what it promises and no more.** In-distribution, coverage at 0.90 is
0.926 (forensic) and 0.900 (CLIP), and averaged over 20 repeated splits the
coverage curves sit on or above the diagonal for both random and
generator-wise splits:

![coverage](../reports/genimage/conformal_coverage.png)

Per held-out generator it breaks. Native CLIP on Wukong covers 0.751 against a
0.90 target, and only 0.613 of Wukong fakes are covered: the model is
confidently wrong about a generator it has not seen, and the conformal layer,
calibrated on other generators, does not notice. Under the control, CLIP on ADM
covers 0.784 (fakes 0.672). The controlled forensic model is the opposite case:
it covers 0.95 to 0.99 on every fold, but with a mean set size of 1.74, i.e. it
answers "could be either" for most images. That is the honest response from a
model with no signal, and it is the uncertainty layer working as designed.

**5. Empty sets are not an out-of-distribution alarm here.** With a strong
classifier, Mondrian conformal can certify alpha = 0.10 while emitting empty
sets: native CLIP returns `∅` for 7.3% of in-distribution test images, and for
14.9% of the unseen Wukong fold. On this data `∅` mostly means "low-confidence
image of a familiar kind", not "new generator". Treat it as an abstention.

### Robustness to post-processing

The in-distribution models (native protocol, fitted on clean images) are scored
on the 2,240 test images after each operation. "Recalibrated" refits only the
calibrator and the conformal quantiles on the calibration images after the same
operation (`DeepfakeDetector.recalibrate`); the classifier is unchanged.

| condition | forensic AUROC | CLIP AUROC | forensic coverage: clean cal / recal | CLIP coverage: clean cal / recal | set size after recal (forensic / CLIP) |
|---|---|---|---|---|---|
| clean | 0.958 | 0.987 | 0.926 | 0.900 | 1.04 / 0.93 |
| JPEG q90 | 0.929 | 0.970 | 0.876 / 0.898 | 0.791 / 0.908 | 1.09 / 1.00 |
| JPEG q75 | 0.937 | 0.976 | 0.864 / 0.896 | 0.862 / 0.892 | 1.05 / 0.95 |
| JPEG q50 | 0.952 | 0.972 | 0.846 / 0.899 | 0.853 / 0.914 | 1.02 / 1.00 |
| downscale 0.5x | **0.785** | 0.942 | 0.726 / 0.900 | 0.808 / 0.882 | 1.45 / 1.01 |
| screenshot | **0.796** | 0.902 | 0.713 / 0.918 | 0.714 / 0.888 | 1.50 / 1.16 |

"Screenshot" crops 1 to 5% off each edge, resizes by 0.8 with bilinear
filtering and saves as JPEG q80.

![robustness](../reports/genimage/robustness.png)

- **Re-compression alone barely hurts ranking.** The source files are already
  JPEG, so further JPEG passes change little (forensic 0.93 to 0.95, CLIP about
  0.97). Resampling is what hurts the forensic features: downscaling and the
  screenshot pipeline cut AUROC to about 0.79. CLIP loses 0.05 to 0.09.
- **Coverage does not survive any of these with the clean calibration.** It
  falls to 0.71 for both backends under the screenshot pipeline. The per-class
  panel shows who pays: post-processed *real* photos get pushed toward "fake"
  (real-class coverage 0.54 forensic, 0.62 CLIP), which in deployment means
  accusing genuine photos. Downscaling breaks the other side for forensic
  (fake coverage 0.56: shrunken fakes look real).
- **Recalibration on matching data restores coverage, at a price.** Refitting
  the calibrator and conformal quantiles on post-processed calibration images
  brings coverage back to 0.88 to 0.92 in every condition. For the forensic
  backend under resampling, the price is a mean set size of about 1.5: half the
  images get "could be either". For CLIP it is much smaller (1.16 for the
  screenshot pipeline). Recalibration buys back validity, not discrimination.

---

## Smoke test: the simulated corpus

`dfdetect demo` still runs the whole pipeline on a bundled corpus of real camera
patches (the photographs shipped with `scikit-image`) paired with **simulated**
generator artefacts, evaluated leave-one-source-out over eight photographs. It
needs no downloads and finishes in a couple of minutes, which makes it a useful
check that the feature extractor, calibrator and conformal layer are wired up.
It is not evidence about real generators: the forensic backend scores AUROC
0.87 there, against 0.72 on the controlled real benchmark above. Its plots and
JSON are written to `reports/` (`reliability.png`, `conformal_coverage.png`,
`risk_coverage.png`, `spectra.png`, `demo_report.json`).

---

## Why these features

The forensic backend uses no pretrained weights and no downloads: 76 features
computed with numpy/scipy, targeting the *physical* difference between a
photograph and a render rather than its content:

- **Azimuthally-averaged power spectrum** (24 radial bins + shape statistics).
  Up-sampling layers in GAN and diffusion decoders leave a signature in the
  high-frequency tail. Real captures decay along a fairly clean power law;
  generated images are deficient, or show periodic checkerboard peaks. The plot
  below is from the simulated corpus:

  ![spectra](../reports/spectra.png)

- **Noise-residual statistics.** Real sensor noise is high-frequency, near-white
  and weakly correlated across R/G/B. Generator "grain" is smooth and
  channel-coupled. Captured via residual moments, cross-channel correlation and
  lag-1/2 autocorrelation (a whiteness test).
- **Sub-lattice energy ratios**, probing demosaicing and up-sampling structure.
- **Block artifacts** at periods 8 (JPEG), 4 and 2 (up-convolution checkerboard).
- **Local-contrast and clipping statistics.** Real photographs clip highlights
  far more often than generated ones do.

The benchmark shows the limits of this family: every one of these cues is
scale-dependent, so they partly measure resolution, and resampling erases much
of what is left. The frozen CLIP backbone is the stronger choice on real data:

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
rather than trusting the caller: omit `X_conf` and it halves the calibration
set instead of silently reusing it.

**Group-wise splitting by default.** `fake/stylegan2/...`, `fake/sdxl/...`,
`real/ffhq/...`: subdirectories become group ids, and splits are made at the
group level so the test set contains generators the model never trained on.
Within-generator scores routinely exceed 0.99 AUROC and mean nothing.

**Mondrian (class-conditional) conformal by default.** Split conformal
guarantees coverage only *on average across classes*, which lets it silently
under-cover the rare, hard class (exactly the fakes you care about) while
over-covering the easy majority. Mondrian pins each class to the target
separately. `tests/test_conformal.py` contains a simulation demonstrating the
difference under asymmetric class difficulty.

**Recalibration is separate from retraining.** `DeepfakeDetector.recalibrate`
refits only the calibrator and conformal quantiles, so a deployment with a
known post-processing pipeline can restore coverage from a few hundred labelled
images without touching the classifier.

**ECE is reported three ways with a bootstrap interval.** Equal-width binned ECE
is positively biased and the bias grows as bins empty out, so equal-mass
("adaptive") ECE and top-label-confidence ECE are reported alongside it, plus
the Murphy decomposition of the Brier score into reliability / resolution /
uncertainty. Because ECE is an average of absolute values, its percentile
bootstrap interval can sit slightly *above* the point estimate for a
well-calibrated model. That is the bias showing, not a bug: read the interval
as "how much of this ECE is noise".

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
  robustness.py      JPEG / downscale / screenshot perturbations, resolution
                     normalisation, evaluation before and after recalibration
  cli.py             demo / train / evaluate / predict / backends
  features/
    forensic.py      76 hand-crafted forensic features (numpy/scipy only)
    backbone.py      optional frozen ResNet-50 / CLIP embeddings
  data/
    demo.py          bundled source-tagged corpus (smoke test)
    synth.py         generator-artifact simulator
    loaders.py       real/ + fake/ folder datasets with group ids
scripts/
  prepare_genimage.py    lay out Unbiased Tiny GenImage for group-wise evaluation
  benchmark_genimage.py  the benchmark above; writes reports/genimage/
  download_data.py       other public corpora (--list also shows the Kaggle set)
reports/genimage/    benchmark figures, tables.md and the full benchmark.json
tests/               75 tests: calibration math, conformal coverage, pipeline,
                     perturbations and recalibration
```

## Limitations

- **One dataset, one image domain.** Everything above is ImageNet-style object
  photos against seven 2021-2023 generators, 800 images each. No faces, no
  recent generators (SDXL, FLUX, current Midjourney), no in-the-wild images.
- **The dataset leaks resolution.** Image size alone separates the classes
  perfectly. The resolution control removes the size cue but introduces its own
  resampling (most visibly the 2x upscale of BigGAN), so even the controlled
  numbers are not free of preprocessing artefacts. The native numbers are
  reported only to show how large the leak is.
- **The forensic features do not generalise across generators.** Under the
  control they reach 0.72 mean LOGO AUROC and chance on Stable Diffusion 1.5,
  and resampling alone cuts them to about 0.79 even in-distribution. Use them
  as a zero-download smoke test or as an auxiliary signal, not as the detector.
- **The conformal guarantee is marginal and conditional on exchangeability, and
  it fails on real shifts.** Coverage drops to 0.75 on an unseen generator
  (native CLIP, Wukong) and to 0.71 after a screenshot pipeline. Recalibration
  on matching data restores it, but only for shifts you know about and can
  label. Treat a new generator or a new sharing platform as uncalibrated until
  you have recalibrated on it.
- **Empty prediction sets are not a reliable novelty detector** on this data;
  they appear on familiar images too.
- Only whole-image classification. No face detection, no localisation of the
  manipulated region, no video or temporal consistency.

## References

- Zhu et al., *GenImage: A Million-Scale Benchmark for Detecting AI-Generated
  Image*, NeurIPS 2023 Datasets and Benchmarks.
- Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017.
- Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction*, 2021.
- Vovk, Gammerman & Shafer, *Algorithmic Learning in a Random World*, 2005.
- Sadinle, Lei & Wasserman, *Least Ambiguous Set-Valued Classifiers*, JASA 2019.
- Durall, Keuper & Keuper, *Watch your Up-Convolution*, CVPR 2020.
- Wang et al., *CNN-generated images are surprisingly easy to spot*, CVPR 2020.
- Ojha, Li & Lee, *Towards Universal Fake Image Detectors*, CVPR 2023.
- Zhang, Karaman & Chang, *Detecting and Simulating Artifacts in GAN Fake
  Images*, WIFS 2019.
