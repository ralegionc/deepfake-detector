#!/usr/bin/env python3
"""Minimal end-to-end example using the library directly rather than the CLI."""

import numpy as np

from dfdetect import DeepfakeDetector, DetectorConfig
from dfdetect.data import build_demo_corpus
from dfdetect.features import batch_forensic_features
from dfdetect.model import split_indices

corpus = build_demo_corpus(seed=0)
print(corpus.summary(), "\n")

X = batch_forensic_features(corpus.images)
y = corpus.labels

# Split BY SOURCE PHOTO, never by patch -- crops of one photo in both train and
# test would turn memorised sensor noise into apparent accuracy.
tr, cal, conf, te = split_indices(len(y), corpus.sources, seed=0)

det = DeepfakeDetector(DetectorConfig(alpha=0.10)).fit(
    X[tr], y[tr], X[cal], y[cal], X[conf], y[conf]
)

res = det.evaluate(X[te], y[te])
d, c = res["discrimination"], res["calibration_calibrated"]
print(f"\nAUROC {d['auroc']:.3f}   accuracy {d['accuracy']:.3f}")
print(f"ECE   {c['ece']:.3f}   Brier {c['brier']:.3f}")
print("conformal @ alpha=0.1:", res["conformal"]["alpha=0.1"])

print("\nSample verdicts:")
for i, v in zip(te[:3], det.report(X[te[:3]])):
    print(f"\n[truth: {'real' if y[i] == 0 else 'fake'}]")
    print(v)

# The same detector, asked for a stricter error rate: sets get wider.
for alpha in (0.20, 0.10, 0.01):
    sizes = [len(v.prediction_set) for v in det.report(X[te], alpha=alpha, explain=False)]
    print(f"\nalpha={alpha:.2f}: mean set size {np.mean(sizes):.2f}, "
          f"abstain {np.mean(np.array(sizes) == 2):.0%}, "
          f"empty/OOD {np.mean(np.array(sizes) == 0):.0%}")
