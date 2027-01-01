#!/usr/bin/env python3
"""Fetch a public real-vs-synthetic image dataset into the real/ + fake/ layout.

The bundled demo corpus uses *simulated* generator artifacts, which validates
the pipeline but tells you nothing about performance on real generative-model
output. This script pulls an actual dataset so you can train something you can
quote.

Usage
-----
    python scripts/download_data.py --list
    python scripts/download_data.py --dataset artifact --out data/artifact
    dfdetect train --real-dir data/artifact/real --fake-dir data/artifact/fake

Requires ``pip install datasets huggingface_hub`` and network access to
huggingface.co.

A note on which dataset to pick
-------------------------------
The single most important property is **how many distinct generators the fake
class contains**. A detector trained and tested on one generator will score
near-perfectly and generalise to nothing; this is the dominant failure mode in
the literature. Prefer a corpus with several generators, put *different*
generators in the train and test splits, and let the loader's group-splitting
do its job -- the folder layout ``fake/<generator-name>/...`` is what turns
that on.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Datasets hosted on Kaggle rather than the Hugging Face Hub. This script does
# not download them; --list prints the commands to use instead.
KAGGLE_DATASETS = {
    "genimage-tiny": {
        "ref": "cartografia/unbiased-tiny-genimage",
        "note": "Seven generators (ADM, BigGAN, GLIDE, Midjourney, SD 1.5, VQDM, "
                "Wukong) + ImageNet reals, all JPEG q~96. The dataset used for the "
                "benchmark in docs/TECHNICAL.md. Image size still gives the class "
                "away; see the resolution control there.",
        "next": "kaggle datasets download cartografia/unbiased-tiny-genimage -p data/utg_zip\n"
                "      python scripts/prepare_genimage.py --zip "
                "data/utg_zip/unbiased-tiny-genimage.zip --out data/genimage_tiny",
    },
}

# Hugging Face datasets this script can download directly.
DATASETS = {
    "artifact": {
        "repo": "nickmuchi/artifact-dataset-subset",
        "note": "Mixed real photos + several GAN/diffusion generators. "
                "Good multi-generator starting point.",
    },
    "cifake": {
        "repo": "dragonintelligence/CIFAKE-image-dataset",
        "note": "60k real (CIFAR-10) vs 60k Stable-Diffusion images at 32x32. "
                "Large and easy to fetch, but ONE generator and tiny images -- "
                "expect an inflated score that will not transfer.",
    },
    "deepfake-faces": {
        "repo": "JamieWithofs/Deepfake-and-real-images",
        "note": "Face crops, real vs manipulated. Closer to the classic "
                "'deepfake' framing than the diffusion-image datasets.",
    },
}


def cmd_list() -> int:
    print("Candidate public datasets (download with --dataset NAME):\n")
    for k, v in DATASETS.items():
        print(f"  {k}")
        print(f"    repo: {v['repo']}")
        print(f"    {v['note']}\n")
    print("On Kaggle (needs the kaggle CLI and an API token; not downloaded by this script):\n")
    for k, v in KAGGLE_DATASETS.items():
        print(f"  {k}")
        print(f"    kaggle: {v['ref']}")
        print(f"    {v['note']}")
        print(f"    get it with:\n      {v['next']}\n")
    print("Check each dataset's licence and terms before use. Several deepfake")
    print("corpora restrict redistribution or require a signed agreement.")
    return 0


def cmd_download(name: str, out: Path, limit: int | None) -> int:
    if name in KAGGLE_DATASETS:
        print(f"{name} is on Kaggle; this script does not fetch it. Run:\n"
              f"      {KAGGLE_DATASETS[name]['next']}", file=sys.stderr)
        return 2
    try:
        from datasets import load_dataset
    except ImportError:
        print(
            "This needs the 'datasets' package:\n"
            "    pip install datasets huggingface_hub",
            file=sys.stderr,
        )
        return 2

    if name not in DATASETS:
        print(f"unknown dataset {name!r}; try --list", file=sys.stderr)
        return 2

    repo = DATASETS[name]["repo"]
    print(f"Loading {repo} ...")
    ds = load_dataset(repo, split="train", streaming=limit is not None)

    real_dir = out / "real" / name
    fake_dir = out / "fake" / name
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    n_real = n_fake = 0
    for i, ex in enumerate(ds):
        if limit is not None and (n_real + n_fake) >= 2 * limit:
            break
        img = ex.get("image") or ex.get("img")
        label = ex.get("label", ex.get("labels"))
        if img is None or label is None:
            if i == 0:
                print(f"unexpected columns: {list(ex)}", file=sys.stderr)
            continue
        # Convention varies between datasets; 0 is usually 'real'/'REAL'.
        is_fake = int(label) == 1
        if limit is not None and ((is_fake and n_fake >= limit)
                                  or (not is_fake and n_real >= limit)):
            continue
        d = fake_dir if is_fake else real_dir
        idx = n_fake if is_fake else n_real
        img.convert("RGB").save(d / f"{idx:06d}.png")
        n_fake += is_fake
        n_real += not is_fake
        if (n_real + n_fake) % 500 == 0:
            print(f"  {n_real} real / {n_fake} fake", flush=True)

    print(f"\nWrote {n_real} real -> {real_dir}")
    print(f"Wrote {n_fake} fake -> {fake_dir}")
    print("\nNext:")
    print(f"  dfdetect train --real-dir {out / 'real'} --fake-dir {out / 'fake'} \\")
    print("      --backend forensic --out artifacts/model.pkl")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="show candidate datasets")
    ap.add_argument("--dataset", default=None,
                    choices=sorted({**DATASETS, **KAGGLE_DATASETS}))
    ap.add_argument("--out", default="data/downloaded", type=Path)
    ap.add_argument("--limit", type=int, default=2000,
                    help="max images per class (None for everything)")
    a = ap.parse_args()

    if a.list or a.dataset is None:
        return cmd_list()
    return cmd_download(a.dataset, a.out, a.limit)


if __name__ == "__main__":
    raise SystemExit(main())
