"""Loading real datasets from disk.

Expected layout::

    dataset/
      real/   img0001.jpg ...
      fake/   img0001.png ...

Optionally with a per-class subdirectory naming the *source* (camera model,
generator, dataset release)::

    dataset/
      real/  ffhq/...  celeba/...
      fake/  stylegan2/...  sdxl/...  midjourney/...

If those subdirectories exist they are used as **group ids**, and the CLI will
split by group rather than at random. That turns the evaluation into a
cross-generator test, which is the only kind whose numbers survive contact with
reality: detectors routinely score 0.99 AUROC within a generator and near
chance on an unseen one.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["ImageFolderDataset", "load_real_fake_dirs", "load_image", "IMAGE_EXTS"]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_image(path: str | os.PathLike, max_side: int | None = 1024) -> np.ndarray:
    """Read an image as HxWx3 uint8, optionally downscaling very large inputs."""
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        if max_side is not None and max(im.size) > max_side:
            scale = max_side / max(im.size)
            im = im.resize(
                (max(1, int(im.width * scale)), max(1, int(im.height * scale))),
                Image.BICUBIC,
            )
        return np.asarray(im).astype(np.uint8)


@dataclass
class ImageFolderDataset:
    paths: list[Path]
    labels: np.ndarray
    groups: np.ndarray
    group_names: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.paths)

    def load(self, max_side: int | None = 1024, progress: bool = False):
        for i, p in enumerate(self.paths):
            if progress and (i + 1) % 200 == 0:
                print(f"  loaded {i + 1}/{len(self.paths)}", flush=True)
            yield load_image(p, max_side)

    def summary(self) -> str:
        lines = [
            f"{len(self)} images "
            f"({int((self.labels == 0).sum())} real / {int((self.labels == 1).sum())} fake)"
        ]
        for i, nm in enumerate(self.group_names):
            m = self.groups == i
            n_real = int(((self.labels == 0) & m).sum())
            n_fake = int(((self.labels == 1) & m).sum())
            lines.append(f"  {nm:<26s} {n_real:5d} real  {n_fake:5d} fake")
        return "\n".join(lines)


def _scan(root: Path) -> list[tuple[Path, str]]:
    """Return (path, group) pairs; group is the first subdirectory name."""
    out: list[tuple[Path, str]] = []
    if not root.is_dir():
        raise FileNotFoundError(f"not a directory: {root}")
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            rel = p.relative_to(root)
            group = rel.parts[0] if len(rel.parts) > 1 else root.name
            out.append((p, group))
    return out


def load_real_fake_dirs(
    real_dir: str | os.PathLike,
    fake_dir: str | os.PathLike,
    limit_per_class: int | None = None,
    seed: int = 0,
) -> ImageFolderDataset:
    """Index a real/ + fake/ directory pair into an :class:`ImageFolderDataset`."""
    rng = np.random.default_rng(seed)
    entries: list[tuple[Path, int, str]] = []
    for label, root in ((0, Path(real_dir)), (1, Path(fake_dir))):
        found = _scan(root)
        if not found:
            raise FileNotFoundError(
                f"no images with extensions {sorted(IMAGE_EXTS)} under {root}"
            )
        if limit_per_class is not None and len(found) > limit_per_class:
            idx = rng.choice(len(found), limit_per_class, replace=False)
            found = [found[i] for i in sorted(idx)]
        entries += [(p, label, g) for p, g in found]

    group_names = sorted({g for _, _, g in entries})
    gi = {g: i for i, g in enumerate(group_names)}
    return ImageFolderDataset(
        paths=[e[0] for e in entries],
        labels=np.asarray([e[1] for e in entries], dtype=int),
        groups=np.asarray([gi[e[2]] for e in entries], dtype=int),
        group_names=group_names,
    )
