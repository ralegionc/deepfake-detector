"""Hand-crafted forensic features for synthetic-image detection.

These features target the *physical* differences between a photograph and an
image produced by a generative model, rather than semantic content. They are
deliberately dependency-light (numpy/scipy only) so the whole pipeline runs on
CPU with no model weights to download.

Feature families
----------------
1. **Azimuthally-averaged power spectrum** (Durall et al. 2020; Dzanic et al.
   2020). Up-sampling layers in GANs/diffusion decoders leave a characteristic
   signature in the high-frequency tail of the 2-D Fourier spectrum: real
   camera images have a smooth, roughly power-law decay, while generated
   images are typically deficient (over-smoothed) or show periodic peaks
   (checkerboard artifacts from transposed convolutions).
2. **Noise residual statistics** (PRNU/SPN forensics, Lukas et al. 2006).
   Sensor noise in a real photo is high-frequency, near-white, and weakly
   correlated across colour channels. Synthesised images inherit the
   generator's smooth prior, so the residual is lower-variance and much more
   correlated between R, G and B.
3. **Cross-channel / demosaicing consistency.** Real cameras interpolate a
   Bayer mosaic, leaving subtle even/odd-pixel correlations that generators do
   not reproduce.
4. **Block artifacts.** JPEG blockiness at the 8x8 grid, measured as boundary
   vs. interior gradient energy.
5. **Local-variance and texture statistics.** Generated content tends to have
   a narrower distribution of local contrast.

Every feature is scale-aware: inputs are resized/cropped to a fixed patch size
before analysis so that spectra are comparable across images.

References
----------
Durall, Keuper & Keuper, "Watch your Up-Convolution", CVPR 2020.
Dzanic, Shah & Witherden, "Fourier Spectrum Discrepancies", NeurIPS 2020.
Wang et al., "CNN-generated images are surprisingly easy to spot", CVPR 2020.
Lukas, Fridrich & Goljan, "Digital camera identification from sensor noise",
    IEEE TIFS 2006.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, stats

__all__ = [
    "PATCH_SIZE",
    "N_RADIAL_BINS",
    "forensic_features",
    "feature_names",
    "radial_power_spectrum",
    "batch_forensic_features",
]

PATCH_SIZE = 128
N_RADIAL_BINS = 24
_EPS = 1e-12


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _as_float_rgb(img: np.ndarray) -> np.ndarray:
    """Coerce an image to float32 RGB in [0, 1]."""
    a = np.asarray(img)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    if a.ndim != 3:
        raise ValueError(f"expected HxW or HxWxC image, got shape {a.shape}")
    if a.shape[2] == 4:  # drop alpha
        a = a[..., :3]
    if a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    if a.shape[2] != 3:
        raise ValueError(f"expected 3 colour channels, got {a.shape[2]}")
    a = a.astype(np.float32)
    if a.max() > 1.5:  # uint8-like
        a = a / 255.0
    return np.clip(a, 0.0, 1.0)


def _center_crop(a: np.ndarray, size: int) -> np.ndarray:
    h, w = a.shape[:2]
    if h < size or w < size:
        ph, pw = max(0, size - h), max(0, size - w)
        a = np.pad(a, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        h, w = a.shape[:2]
    top, left = (h - size) // 2, (w - size) // 2
    return a[top : top + size, left : left + size]


def _luma(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _safe_stats(x: np.ndarray) -> tuple[float, float, float, float]:
    """(std, skew, excess-kurtosis, mean |x|) with guards for constant input."""
    x = x.ravel()
    sd = float(np.std(x))
    if sd < _EPS:
        return 0.0, 0.0, 0.0, 0.0
    return (
        sd,
        float(stats.skew(x)),
        float(stats.kurtosis(x)),  # Fisher: 0 for a Gaussian
        float(np.mean(np.abs(x))),
    )


# --------------------------------------------------------------------------- #
# 1. spectral
# --------------------------------------------------------------------------- #
def radial_power_spectrum(
    gray: np.ndarray, n_bins: int = N_RADIAL_BINS
) -> np.ndarray:
    """Azimuthally-averaged log power spectrum, normalised to start at 0.

    A Hann window is applied first to suppress the spectral leakage that the
    image border would otherwise produce (this leakage is itself a strong
    confounder and would swamp the generator signature).

    Returns
    -------
    ndarray of shape (n_bins,)
        Mean log10 power in each radial frequency band, with the lowest band
        subtracted so the curve describes *decay shape* rather than overall
        image energy (which depends on content, not on provenance).
    """
    g = gray - gray.mean()
    h, w = g.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    f = np.fft.fftshift(np.fft.fft2(g * win))
    power = np.abs(f) ** 2

    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.ogrid[:h, :w]
    r = np.sqrt(((yy - cy) / (h / 2.0)) ** 2 + ((xx - cx) / (w / 2.0)) ** 2)
    r = np.clip(r, 0, 1.0)

    # Uniform bins over normalised radius; radius 1.0 == Nyquist along an axis.
    idx = np.minimum((r * n_bins).astype(np.int32), n_bins - 1)
    sums = np.bincount(idx.ravel(), weights=power.ravel(), minlength=n_bins)
    counts = np.bincount(idx.ravel(), minlength=n_bins).astype(np.float64)
    prof = sums / np.maximum(counts, 1.0)
    logprof = np.log10(prof + _EPS)
    return (logprof - logprof[0]).astype(np.float32)


def _spectral_features(gray: np.ndarray) -> tuple[np.ndarray, list[str]]:
    prof = radial_power_spectrum(gray)
    names = [f"spec_bin_{i:02d}" for i in range(prof.size)]

    # Slope of the tail (real photos follow a fairly clean power law).
    hi = prof[len(prof) // 2 :]
    x = np.arange(hi.size, dtype=np.float64)
    slope = float(np.polyfit(x, hi.astype(np.float64), 1)[0]) if hi.size > 2 else 0.0
    resid = hi - np.polyval(np.polyfit(x, hi.astype(np.float64), 1), x)
    extras = np.array(
        [
            slope,
            float(np.std(resid)),           # deviation from power-law decay
            float(np.max(np.abs(np.diff(prof)))),  # sharpest spectral step
            float(prof[-1]),                # total high-frequency deficiency
            float(prof[-1] - prof[-len(prof) // 4]),
        ],
        dtype=np.float32,
    )
    extra_names = [
        "spec_tail_slope",
        "spec_tail_residual_std",
        "spec_max_step",
        "spec_nyquist_level",
        "spec_hf_dropoff",
    ]
    return np.concatenate([prof, extras]), names + extra_names


# --------------------------------------------------------------------------- #
# 2/3. noise residual + cross-channel
# --------------------------------------------------------------------------- #
def _residual(rgb: np.ndarray) -> np.ndarray:
    """High-frequency residual: image minus an edge-preserving smooth version.

    A 3x3 median filter removes sensor noise while keeping edges, so the
    residual isolates the noise/texture layer rather than image structure.
    """
    smooth = np.stack(
        [ndimage.median_filter(rgb[..., c], size=3) for c in range(3)], axis=-1
    )
    return rgb - smooth


def _residual_features(rgb: np.ndarray) -> tuple[np.ndarray, list[str]]:
    res = _residual(rgb)
    vals, names = [], []

    for c, ch in enumerate("rgb"):
        sd, sk, ku, mad = _safe_stats(res[..., c])
        vals += [sd, sk, ku, mad]
        names += [f"res_{ch}_std", f"res_{ch}_skew", f"res_{ch}_kurt", f"res_{ch}_mad"]

    # Cross-channel correlation of the residual. Real sensor noise is largely
    # independent per channel after demosaicing; generator output is not.
    flat = res.reshape(-1, 3)
    sd = flat.std(axis=0)
    if np.all(sd > _EPS):
        corr = np.corrcoef(flat, rowvar=False)
        cc = [float(corr[0, 1]), float(corr[0, 2]), float(corr[1, 2])]
    else:
        cc = [0.0, 0.0, 0.0]
    vals += cc + [float(np.mean(cc))]
    names += ["res_corr_rg", "res_corr_rb", "res_corr_gb", "res_corr_mean"]

    # Even/odd sub-lattice energy ratio -- a demosaicing / up-sampling probe.
    lum_res = _luma(res)
    e_ee = float(np.mean(lum_res[0::2, 0::2] ** 2))
    e_oo = float(np.mean(lum_res[1::2, 1::2] ** 2))
    e_eo = float(np.mean(lum_res[0::2, 1::2] ** 2))
    e_oe = float(np.mean(lum_res[1::2, 0::2] ** 2))
    tot = e_ee + e_oo + e_eo + e_oe + _EPS
    vals += [e_ee / tot, e_oo / tot, e_eo / tot, e_oe / tot]
    names += ["lat_ee", "lat_oo", "lat_eo", "lat_oe"]

    # Residual autocorrelation at lag 1 and 2: whiteness test.
    lr = lum_res - lum_res.mean()
    denom = float(np.sum(lr * lr)) + _EPS
    for lag in (1, 2):
        ac_h = float(np.sum(lr[:, :-lag] * lr[:, lag:])) / denom
        ac_v = float(np.sum(lr[:-lag, :] * lr[lag:, :])) / denom
        vals += [ac_h, ac_v]
        names += [f"res_acf_h{lag}", f"res_acf_v{lag}"]

    return np.asarray(vals, dtype=np.float32), names


# --------------------------------------------------------------------------- #
# 4. block artifacts
# --------------------------------------------------------------------------- #
def _blockiness_features(gray: np.ndarray) -> tuple[np.ndarray, list[str]]:
    dh = np.abs(np.diff(gray, axis=1))
    dv = np.abs(np.diff(gray, axis=0))

    def _ratio(d: np.ndarray, axis: int, period: int) -> float:
        n = d.shape[axis]
        idx = np.arange(n)
        on = idx % period == (period - 1)
        if on.sum() == 0 or (~on).sum() == 0:
            return 1.0
        sl_on = d[:, on] if axis == 1 else d[on, :]
        sl_off = d[:, ~on] if axis == 1 else d[~on, :]
        return float(sl_on.mean() / (sl_off.mean() + _EPS))

    vals = [
        _ratio(dh, 1, 8),   # JPEG 8x8 grid
        _ratio(dv, 0, 8),
        _ratio(dh, 1, 2),   # 2x up-sampling checkerboard
        _ratio(dv, 0, 2),
        _ratio(dh, 1, 4),
        _ratio(dv, 0, 4),
    ]
    names = [
        "block8_h", "block8_v", "block2_h", "block2_v", "block4_h", "block4_v",
    ]
    return np.asarray(vals, dtype=np.float32), names


# --------------------------------------------------------------------------- #
# 5. texture / local contrast
# --------------------------------------------------------------------------- #
def _texture_features(rgb: np.ndarray, gray: np.ndarray) -> tuple[np.ndarray, list[str]]:
    local_mean = ndimage.uniform_filter(gray, size=7)
    local_var = np.maximum(ndimage.uniform_filter(gray**2, size=7) - local_mean**2, 0.0)
    lv = np.sqrt(local_var)

    lap = ndimage.laplace(gray)
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    gmag = np.sqrt(gx**2 + gy**2)

    sat = rgb.max(axis=2) - rgb.min(axis=2)

    vals = [
        float(lv.mean()), float(lv.std()),
        float(stats.skew(lv.ravel())), float(stats.kurtosis(lv.ravel())),
        float(np.percentile(lv, 10)), float(np.percentile(lv, 90)),
        float(np.abs(lap).mean()), float(np.abs(lap).std()),
        float(gmag.mean()), float(gmag.std()),
        float(np.mean(np.abs(np.diff(gray, axis=0)))
              + np.mean(np.abs(np.diff(gray, axis=1)))),  # total variation
        float(sat.mean()), float(sat.std()),
        float(gray.mean()), float(gray.std()),
        # Fraction of pixels clipped at either end of the range -- real
        # photographs clip highlights far more often than generated images.
        float(np.mean(rgb > 0.99)), float(np.mean(rgb < 0.01)),
    ]
    names = [
        "lvar_mean", "lvar_std", "lvar_skew", "lvar_kurt", "lvar_p10", "lvar_p90",
        "lap_mean", "lap_std", "grad_mean", "grad_std", "tv",
        "sat_mean", "sat_std", "luma_mean", "luma_std",
        "clip_high_frac", "clip_low_frac",
    ]
    return np.asarray(vals, dtype=np.float32), names


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def forensic_features(img: np.ndarray, patch_size: int = PATCH_SIZE) -> np.ndarray:
    """Extract the full forensic feature vector from a single image."""
    rgb = _center_crop(_as_float_rgb(img), patch_size)
    gray = _luma(rgb)

    parts = [
        _spectral_features(gray)[0],
        _residual_features(rgb)[0],
        _blockiness_features(gray)[0],
        _texture_features(rgb, gray)[0],
    ]
    v = np.concatenate(parts).astype(np.float32)
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


def feature_names(patch_size: int = PATCH_SIZE) -> list[str]:
    """Names aligned 1:1 with :func:`forensic_features` output."""
    dummy = np.zeros((patch_size, patch_size, 3), dtype=np.float32)
    gray = _luma(dummy)
    return (
        _spectral_features(gray)[1]
        + _residual_features(dummy)[1]
        + _blockiness_features(gray)[1]
        + _texture_features(dummy, gray)[1]
    )


def batch_forensic_features(
    images, patch_size: int = PATCH_SIZE, progress: bool = False
) -> np.ndarray:
    """Feature matrix (n_samples, n_features) for an iterable of images."""
    out = []
    images = list(images)
    for i, im in enumerate(images):
        out.append(forensic_features(im, patch_size))
        if progress and (i + 1) % 100 == 0:
            print(f"  features: {i + 1}/{len(images)}", flush=True)
    return np.stack(out) if out else np.zeros((0, len(feature_names(patch_size))))
