#!/usr/bin/env python3
"""Lay out a subset of "Unbiased Tiny GenImage" in the real/ + fake/ format.

Source: https://www.kaggle.com/datasets/cartografia/unbiased-tiny-genimage
(download the zip with ``kaggle datasets download cartografia/unbiased-tiny-genimage``).

The archive holds 2,500 images from each of seven generators (ADM, BigGAN,
GLIDE, Midjourney, Stable Diffusion 1.5, VQDM, Wukong) and a single pool of
5,828 real ImageNet validation photos under ``Nature/``. Every file, real or
fake, is a JPEG at quality ~96, which removes the best-known shortcut in the
original GenImage release (real = JPEG, fake = PNG).

The real photos are one shared pool, but leave-one-generator-out needs every
held-out fold to contain both classes. So the real pool is shuffled and dealt
into one disjoint slice per generator: ``real/<generator>/`` and
``fake/<generator>/`` then share a group id, and holding out a group means
testing on a generator the model never saw plus real photos it never saw.

Files are copied byte-for-byte; nothing is re-encoded.

Usage::

    python scripts/prepare_genimage.py --zip data/utg_zip/unbiased-tiny-genimage.zip \
        --out data/genimage_tiny --per-generator 800
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np

REAL_DIR = "Nature"


def plan_subset(
    names: list[str], per_generator: int, seed: int = 0
) -> list[tuple[str, str, str]]:
    """Return ``(archive_name, class, group)`` triples for the subset.

    ``class`` is ``"real"`` or ``"fake"``; ``group`` is the generator name.
    Each generator gets ``per_generator`` fakes and a disjoint slice of
    ``per_generator`` real photos (fewer if the real pool runs out).
    """
    rng = np.random.default_rng(seed)
    by_dir: dict[str, list[str]] = {}
    for n in names:
        if n.endswith("/") or "/" not in n:
            continue
        top = n.split("/", 1)[0]
        by_dir.setdefault(top, []).append(n)
    if REAL_DIR not in by_dir:
        raise ValueError(f"archive has no {REAL_DIR}/ directory of real images")

    generators = sorted(g for g in by_dir if g != REAL_DIR)
    real = sorted(by_dir[REAL_DIR])
    real = [real[i] for i in rng.permutation(len(real))]
    n_real_each = min(per_generator, len(real) // len(generators))

    out: list[tuple[str, str, str]] = []
    for gi, g in enumerate(generators):
        fakes = sorted(by_dir[g])
        k = min(per_generator, len(fakes))
        pick = rng.choice(len(fakes), k, replace=False)
        out += [(fakes[i], "fake", g) for i in sorted(pick)]
        out += [(r, "real", g) for r in real[gi * n_real_each : (gi + 1) * n_real_each]]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--per-generator", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    with zipfile.ZipFile(a.zip) as z:
        plan = plan_subset(z.namelist(), a.per_generator, a.seed)
        for i, (name, cls, group) in enumerate(plan):
            dst = a.out / cls / group / Path(name).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                dst.write_bytes(z.read(name))
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(plan)}", flush=True)
    n_fake = sum(c == "fake" for _, c, _ in plan)
    print(f"wrote {len(plan)} images ({len(plan) - n_fake} real / {n_fake} fake) to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
