"""Optional deep-backbone feature extractors.

The forensic backend in :mod:`dfdetect.features.forensic` needs no downloads
and is what the bundled demo uses. When you have `torch` installed and network
access to model weights, a frozen pretrained backbone usually gives a stronger
representation -- especially for *cross-generator* generalisation, where
low-level forensic cues can be wiped out by re-compression or resizing.

Nothing here is imported at package import time; `torch` stays an optional
dependency and a helpful error is raised only if you actually ask for it.

Backends
--------
``resnet50``  torchvision ResNet-50 (ImageNet), 2048-d penultimate pooled
              features. Small download, no extra packages.
``clip``      open_clip ViT-B/32 image embeddings, 512-d. Better cross-domain
              behaviour; reproduces the "linear probe on CLIP features"
              baseline from Ojha et al., CVPR 2023, which is a strong and
              very cheap synthetic-image detector.

Both are used *frozen*: we only ever train the linear head on top, which is
what keeps the calibration story clean (few parameters, plenty of data per
parameter, so the calibrator is fitting genuine miscalibration rather than
overfitting noise).
"""

from __future__ import annotations

import numpy as np

__all__ = ["BackboneExtractor", "available_backends"]

_TORCH_HINT = (
    "This backend needs PyTorch. Install the CPU build with:\n"
    "    pip install torch torchvision --index-url "
    "https://download.pytorch.org/whl/cpu\n"
    "Or stay on the zero-dependency path with --backend forensic."
)


def available_backends() -> list[str]:
    """Backends importable in the current environment."""
    out = ["forensic"]
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401

        out.append("resnet50")
    except Exception:
        return out
    try:
        import open_clip  # noqa: F401

        out.append("clip")
    except Exception:
        pass
    return out


class BackboneExtractor:
    """Frozen pretrained image encoder producing a fixed-length embedding.

    Parameters
    ----------
    name : {"resnet50", "clip"}
    device : str, default "cpu"
    batch_size : int, default 32
    """

    def __init__(self, name: str = "resnet50", device: str = "cpu", batch_size: int = 32):
        self.name = name
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._preprocess = None
        self._dim: int | None = None

    # -- lazy construction -------------------------------------------------- #
    def _build(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ImportError(_TORCH_HINT) from exc

        if self.name == "resnet50":
            import torchvision.transforms as T
            from torchvision.models import ResNet50_Weights, resnet50

            weights = ResNet50_Weights.IMAGENET1K_V2
            model = resnet50(weights=weights)
            model.fc = torch.nn.Identity()
            self._preprocess = weights.transforms()
            self._dim = 2048
        elif self.name == "clip":
            try:
                import open_clip
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "The clip backend needs open_clip: pip install open_clip_torch"
                ) from exc
            model, _, preprocess = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="openai"
            )
            model = model.visual
            self._preprocess = preprocess
            self._dim = 512
        else:
            raise ValueError(
                f"unknown backbone {self.name!r}; choose from {available_backends()}"
            )

        model.eval().to(self.device)
        for p in model.parameters():
            p.requires_grad_(False)
        self._model = model

    @property
    def dim(self) -> int:
        self._build()
        assert self._dim is not None
        return self._dim

    # -- inference ---------------------------------------------------------- #
    def __call__(self, images, progress: bool = False) -> np.ndarray:
        """Embed an iterable of HxWx3 uint8 arrays into (n, dim) float32."""
        import torch
        from PIL import Image

        self._build()
        images = list(images)
        feats = []
        for start in range(0, len(images), self.batch_size):
            chunk = images[start : start + self.batch_size]
            batch = torch.stack(
                [
                    self._preprocess(Image.fromarray(np.asarray(im).astype("uint8")))
                    for im in chunk
                ]
            ).to(self.device)
            with torch.no_grad():
                out = self._model(batch)
            feats.append(out.float().cpu().numpy())
            if progress:
                print(
                    f"  backbone: {min(start + self.batch_size, len(images))}"
                    f"/{len(images)}",
                    flush=True,
                )
        if not feats:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.concatenate(feats, axis=0).astype(np.float32)


def build_extractor(backend: str, patch_size: int = 128, **kwargs):
    """Return a callable ``images -> (n, d)`` for the requested backend."""
    if backend == "forensic":
        from .forensic import batch_forensic_features

        def _fn(images, progress: bool = False):
            return batch_forensic_features(
                images, patch_size=patch_size, progress=progress
            )

        return _fn
    return BackboneExtractor(backend, **kwargs)
