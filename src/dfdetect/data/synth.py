"""Generator-artifact simulator.

This module *simulates* the low-level fingerprints that generative image
models leave behind, so the full pipeline can be trained and validated without
downloading a multi-gigabyte deepfake corpus. Simulating up-sampling artifacts
to train a detector is an established technique, not a shortcut invented here
(Zhang, Karaman & Chang, "Detecting and Simulating Artifacts in GAN Fake
Images", WIFS 2019; Wang et al., CVPR 2020, show that a detector trained on a
single generator's artifacts transfers broadly).

**Read this before quoting any number from the demo.** A detector trained only
on simulated artifacts is a *validated pipeline*, not a validated *model*. It
tells you the feature extractor, the calibrator and the conformal layer are
wired up and behave correctly. It does not tell you how the model performs on
StyleGAN3 or Midjourney output. Point ``dfdetect train`` at real ``real/`` and
``fake/`` folders for that -- see ``scripts/download_data.py``.

Design constraint: the *only* systematic difference between the two classes
must be the generator artifacts. So every nuisance transform (JPEG quality,
resize, brightness jitter) is applied to **both** classes with the same
distribution. Without that discipline the classifier learns "fakes are the
ones saved at quality 70" and reports a beautiful, meaningless AUROC.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image
from scipy import ndimage

__all__ = ["synthesize_fake", "apply_shared_nuisance", "SynthConfig"]


class SynthConfig:
    """Knobs for the artifact simulator.

    Attributes
    ----------
    downscale : tuple
        Range of factors the image is shrunk by before being up-sampled back,
        mimicking a decoder that renders at low resolution then up-converts.
    upsample_modes : tuple
        PIL resampling filters used for the up-convolution. ``NEAREST``
        produces strong checkerboarding (early GANs), ``BILINEAR`` the softer
        spectral deficiency typical of modern diffusion decoders.
    hf_suppress : tuple
        Range of Gaussian blur sigmas applied in addition, controlling how much
        high-frequency energy is removed.
    corr_noise_sigma : tuple
        Amplitude of *spatially correlated* noise added back. Real sensor noise
        is near-white and per-channel independent; generator "grain" is smooth
        and channel-coupled, which the residual features pick up.
    channel_coupling : float
        Fraction of the added noise that is shared across R/G/B.
    """

    downscale = (1.6, 3.0)
    upsample_modes = (Image.NEAREST, Image.BILINEAR, Image.BICUBIC)
    hf_suppress = (0.3, 0.9)
    corr_noise_sigma = (0.004, 0.014)
    corr_noise_smooth = (0.8, 1.8)
    channel_coupling = 0.75
    tone_gamma = (0.92, 1.08)
    saturation = (0.92, 1.10)


def _to_pil(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _to_np(im: Image.Image) -> np.ndarray:
    return np.asarray(im).astype(np.float32)


def synthesize_fake(
    img: np.ndarray, rng: np.random.Generator, cfg: SynthConfig | None = None
) -> np.ndarray:
    """Return a synthetic-looking counterpart of a real image patch.

    Pipeline: down-sample -> up-sample (the "up-convolution") -> suppress
    remaining high frequencies -> add correlated, channel-coupled grain ->
    mild tone/saturation shift. Each stage is randomised so the classifier
    cannot latch onto one fixed setting.
    """
    cfg = cfg or SynthConfig()
    a = np.asarray(img).astype(np.float32)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    h, w = a.shape[:2]

    # 1. up-convolution: render small, then up-sample.
    f = float(rng.uniform(*cfg.downscale))
    small = _to_pil(a).resize(
        (max(8, int(w / f)), max(8, int(h / f))), Image.BICUBIC
    )
    mode = cfg.upsample_modes[int(rng.integers(len(cfg.upsample_modes)))]
    up = _to_np(small.resize((w, h), mode))

    # 2. residual high-frequency suppression (decoder smoothness prior).
    sigma = float(rng.uniform(*cfg.hf_suppress))
    up = np.stack(
        [ndimage.gaussian_filter(up[..., c], sigma) for c in range(3)], axis=-1
    )

    # 3. correlated, channel-coupled grain in place of sensor noise.
    amp = float(rng.uniform(*cfg.corr_noise_sigma)) * 255.0
    smooth = float(rng.uniform(*cfg.corr_noise_smooth))
    shared = ndimage.gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), smooth)
    grain = np.empty_like(up)
    for c in range(3):
        indep = ndimage.gaussian_filter(
            rng.standard_normal((h, w)).astype(np.float32), smooth
        )
        grain[..., c] = cfg.channel_coupling * shared + (1 - cfg.channel_coupling) * indep
    grain /= (grain.std() + 1e-8)
    up = up + amp * grain

    # 4. mild tone / saturation drift.
    g = float(rng.uniform(*cfg.tone_gamma))
    up = 255.0 * np.clip(up / 255.0, 0, 1) ** g
    s = float(rng.uniform(*cfg.saturation))
    lum = up.mean(axis=2, keepdims=True)
    up = lum + s * (up - lum)

    return np.clip(up, 0, 255).astype(np.uint8)


def apply_shared_nuisance(
    img: np.ndarray, rng: np.random.Generator, jpeg_q: tuple[int, int] = (65, 96)
) -> np.ndarray:
    """Nuisance transform applied identically to *both* classes.

    Random JPEG re-compression plus small brightness jitter. Applying this to
    real and fake alike is what stops the classifier solving the task by
    detecting the compression instead of the generator.
    """
    a = np.clip(np.asarray(img), 0, 255).astype(np.uint8)
    b = float(rng.uniform(0.94, 1.06))
    a = np.clip(a.astype(np.float32) * b, 0, 255).astype(np.uint8)

    q = int(rng.integers(jpeg_q[0], jpeg_q[1] + 1))
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB")).astype(np.uint8)
