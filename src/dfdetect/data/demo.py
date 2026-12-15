"""Bundled demo corpus: real camera patches vs. simulated-generator patches.

Source images are the real photographs shipped inside ``scikit-image`` -- all
of them genuine sensor captures (a DSLR, a telescope, a fundus camera, a
microscope), so the "real" class carries authentic noise, demosaicing and
compression statistics rather than anything synthetic.

Each source photo is cut into non-overlapping-ish patches. **Every patch
carries its source-image id**, and all splitting in this project is done
*by source*, never by patch. Random patch-level splits would put crops of the
same photograph in both train and test, and the resulting accuracy would be
memorised sensor noise rather than a detector. The evaluation entry point is
therefore leave-one-source-out cross-validation.

This corpus exists to prove the pipeline is correct end-to-end. For real
results, use ``dfdetect train --real-dir ... --fake-dir ...``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .synth import apply_shared_nuisance, synthesize_fake

__all__ = ["DemoCorpus", "build_demo_corpus", "REAL_SOURCES"]

# Only genuine camera/sensor captures. `colorwheel` and friends are
# computer-generated and would poison the "real" class.
REAL_SOURCES = (
    "astronaut",
    "cat",
    "chelsea",
    "coffee",
    "rocket",
    "retina",
    "hubble_deep_field",
    "immunohistochemistry",
)


@dataclass
class DemoCorpus:
    images: list[np.ndarray]
    labels: np.ndarray      # 0 = real, 1 = fake
    sources: np.ndarray     # source-photo id, for group-wise splitting
    source_names: list[str]

    def __len__(self) -> int:
        return len(self.images)

    def summary(self) -> str:
        lines = [
            f"{len(self)} patches from {len(self.source_names)} source photos "
            f"({int((self.labels == 0).sum())} real / {int((self.labels == 1).sum())} fake)"
        ]
        for i, nm in enumerate(self.source_names):
            m = self.sources == i
            lines.append(f"  {nm:<26s} {int(m.sum()):4d} patches")
        return "\n".join(lines)


def _load_sources(names=REAL_SOURCES) -> list[tuple[str, np.ndarray]]:
    from skimage import data as skdata

    out = []
    for n in names:
        fn = getattr(skdata, n, None)
        if fn is None:
            continue
        try:
            a = np.asarray(fn())
        except Exception:
            continue
        if a.ndim == 2:
            a = np.stack([a] * 3, -1)
        if a.ndim != 3 or a.shape[2] < 3:
            continue
        out.append((n, a[..., :3].astype(np.uint8)))
    if not out:
        raise RuntimeError(
            "no demo source images available; install scikit-image "
            "(pip install scikit-image)"
        )
    return out


def _patches(img: np.ndarray, size: int, stride: int, max_per_source: int, rng):
    h, w = img.shape[:2]
    coords = [
        (y, x)
        for y in range(0, h - size + 1, stride)
        for x in range(0, w - size + 1, stride)
    ]
    if not coords:
        return []
    if len(coords) > max_per_source:
        idx = rng.choice(len(coords), max_per_source, replace=False)
        coords = [coords[i] for i in sorted(idx)]
    out = []
    for y, x in coords:
        p = img[y : y + size, x : x + size]
        # Drop near-flat crops: they carry almost no forensic signal and only
        # add label noise (a black sky patch looks the same either way).
        if float(p.std()) < 6.0:
            continue
        out.append(p)
    return out


def build_demo_corpus(
    patch_size: int = 128,
    stride: int = 64,
    max_per_source: int = 40,
    seed: int = 0,
    jpeg_q: tuple[int, int] = (65, 96),
) -> DemoCorpus:
    """Build the paired real/fake demo corpus.

    Each real patch gets exactly one simulated counterpart, so the classes are
    balanced *and* matched on content -- the classifier cannot win by learning
    "cats are real, textures are fake". Both classes then pass through the same
    randomised JPEG/brightness nuisance transform.
    """
    rng = np.random.default_rng(seed)
    images: list[np.ndarray] = []
    labels: list[int] = []
    sources: list[int] = []
    names: list[str] = []

    for sid, (name, img) in enumerate(_load_sources()):
        names.append(name)
        for p in _patches(img, patch_size, stride, max_per_source, rng):
            images.append(apply_shared_nuisance(p, rng, jpeg_q))
            labels.append(0)
            sources.append(sid)

            images.append(apply_shared_nuisance(synthesize_fake(p, rng), rng, jpeg_q))
            labels.append(1)
            sources.append(sid)

    return DemoCorpus(
        images=images,
        labels=np.asarray(labels, dtype=int),
        sources=np.asarray(sources, dtype=int),
        source_names=names,
    )
