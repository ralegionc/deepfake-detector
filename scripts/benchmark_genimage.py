#!/usr/bin/env python3
"""Real-data benchmark on Unbiased Tiny GenImage: forensic vs CLIP features.

Prepare the data first with ``scripts/prepare_genimage.py``. Then::

    python scripts/benchmark_genimage.py --data data/genimage_tiny --out reports/genimage

Features are cached under ``<data>/features/`` so re-running only re-fits the
(cheap) heads. What it measures, for each feature backend:

* **in-distribution**: one fixed random split, train / cal / conf / test =
  50 / 15 / 15 / 20 %, all seven generators on both sides. AUROC, ECE before
  and after calibration, conformal coverage and set size. Coverage curves are
  averaged over repeated splits, both random and group-wise.
* **leave-one-generator-out**: the existing ``leave_one_group_out`` protocol;
  every fold tests on a generator (and a slice of real photos) the model
  never saw.
* **robustness**: the in-distribution model is scored on the cal / conf / test
  images after JPEG re-compression, downscaling and a screenshot pipeline,
  with the clean calibration and after recalibrating on perturbed images.
* **resolution shortcut**: a logistic regression on image width and height
  alone, to show how much of the task the dataset's resolution confound gives
  away for free.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from dfdetect.data.loaders import load_image, load_real_fake_dirs
from dfdetect.evaluate import (
    _mpl,
    discrimination_metrics,
    leave_one_group_out,
    plot_conformal_coverage,
    plot_reliability,
    repeated_coverage_curve,
    write_report,
)
from dfdetect.features.forensic import forensic_features
from dfdetect.model import DeepfakeDetector, DetectorConfig, split_indices
from dfdetect.robustness import (
    PERTURBATIONS,
    PREPROCESSING,
    apply_perturbation,
    evaluate_under_shift,
    plot_robustness,
)

BACKENDS = ("forensic", "clip")
ALPHAS = (0.05, 0.10, 0.20)
SPLIT = (0.5, 0.15, 0.15, 0.2)


# --------------------------------------------------------------------------- #
# feature extraction (cached)
# --------------------------------------------------------------------------- #
def _load_perturb_forensic(args):
    path, cond, seed = args
    img = apply_perturbation(cond, [load_image(path, max_side=1024)], seed=seed)[0]
    return img, forensic_features(img)


def extract(paths, idx, cond, cache: Path, workers: int, clip) -> dict[str, np.ndarray]:
    f = cache / f"{cond}.npz"
    if f.exists():
        d = np.load(f)
        if np.array_equal(d["idx"], idx):
            return {k: d[k] for k in d.files}
    print(f"[features] {cond}: {len(idx)} images", flush=True)
    t0 = time.time()
    forensic, emb = [], []
    chunk = 256
    with ProcessPoolExecutor(workers) as ex:
        for s in range(0, len(idx), chunk):
            part = idx[s : s + chunk]
            res = list(ex.map(_load_perturb_forensic,
                              [(paths[i], cond, int(i)) for i in part]))
            imgs = [r[0] for r in res]
            forensic.append(np.stack([r[1] for r in res]))
            emb.append(clip(imgs))
            print(f"  {cond}: {s + len(part)}/{len(idx)}  ({time.time() - t0:.0f}s)",
                  flush=True)
    out = {"idx": np.asarray(idx), "forensic": np.concatenate(forensic),
           "clip": np.concatenate(emb)}
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **out)
    return out


def image_sizes(paths) -> np.ndarray:
    from PIL import Image

    out = []
    for p in paths:
        with Image.open(p) as im:
            out.append(im.size)
    return np.asarray(out, dtype=float)


# --------------------------------------------------------------------------- #
# experiments
# --------------------------------------------------------------------------- #
def iid(X, y, split, cfg) -> tuple[dict, DeepfakeDetector]:
    tr, cal, conf, te = split
    det = DeepfakeDetector(cfg).fit(X[tr], y[tr], X[cal], y[cal], X[conf], y[conf],
                                    verbose=False)
    res = det.evaluate(X[te], y[te], alphas=ALPHAS)
    res["calibrator"] = repr(det.calibrator)
    res["_p"], res["_p_raw"] = det.predict_proba(X[te]), det._raw_proba(X[te])
    return res, det


def size_baseline(sizes, y, groups, split) -> dict:
    """AUROC of a shallow decision tree that sees only (width, height)."""
    from sklearn.tree import DecisionTreeClassifier

    def model():
        return DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=0)

    X = np.log(sizes)
    tr, _, _, te = split
    m = model().fit(X[tr], y[tr])
    out = {"iid_auroc": discrimination_metrics(m.predict_proba(X[te])[:, 1], y[te])["auroc"]}
    folds = {}
    for g in np.unique(groups):
        te_g, tr_g = groups == g, groups != g
        m = model().fit(X[tr_g], y[tr_g])
        folds[int(g)] = discrimination_metrics(m.predict_proba(X[te_g])[:, 1], y[te_g])["auroc"]
    out["logo_auroc"] = folds
    return out


def plot_logo(logo: dict, names, path,
              title="Leave-one-generator-out: each bar is a generator the model never saw"):
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(names))
    w = 0.8 / len(logo)
    for i, (b, s) in enumerate(logo.items()):
        au = [f["discrimination"]["auroc"] for f in s["per_fold"]]
        cov = [f["conformal"]["alpha=0.1"]["empirical_coverage"] for f in s["per_fold"]]
        off = (i - (len(logo) - 1) / 2) * w
        bars = ax.bar(x + off, au, w, label=f"{b}: AUROC")
        ax.plot(x + off, cov, "kD", ms=4, mfc=bars.patches[0].get_facecolor())
    ax.plot([], [], "kD", ms=4, label="coverage at target 0.90 (diamond)")
    ax.axhline(0.9, color="k", ls="--", lw=1)
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0.3, 1.13)
    ax.set_title(title)
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8, loc="upper center", ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def row(vals, fmt="{:.3f}"):
    return "| " + " | ".join(v if isinstance(v, str) else fmt.format(v) for v in vals) + " |"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/genimage_tiny", type=Path)
    ap.add_argument("--out", default="reports/genimage", type=Path)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cache = a.data / "features"

    ds = load_real_fake_dirs(a.data / "real", a.data / "fake")
    print(ds.summary())
    paths, y, groups, names = ds.paths, ds.labels, ds.groups, ds.group_names
    n = len(y)
    split = split_indices(n, None, SPLIT, seed=a.seed)
    tr, cal, conf, te = split
    held = np.sort(np.concatenate([cal, conf, te]))

    from dfdetect.features.backbone import BackboneExtractor

    clip = BackboneExtractor("clip", batch_size=32)
    feats = {"clean": extract(paths, np.arange(n), "clean", cache, a.workers, clip)}
    for cond in PERTURBATIONS:
        feats[cond] = extract(paths, held, cond, cache, a.workers, clip)
    for cond in PREPROCESSING:
        feats[cond] = extract(paths, np.arange(n), cond, cache, a.workers, clip)

    report: dict = {"dataset": {"n": n, "groups": names, "split": SPLIT,
                                "n_train": len(tr), "n_cal": len(cal),
                                "n_conf": len(conf), "n_test": len(te)}}
    sizes = image_sizes(paths)
    report["size_baseline"] = size_baseline(sizes, y, groups, split)
    report["size_baseline"]["logo_auroc"] = {
        names[g]: v for g, v in report["size_baseline"]["logo_auroc"].items()}

    iid_res, logo_res, rob, curves, rel_iid, rel_logo = {}, {}, {}, {}, {}, {}
    for b in BACKENDS:
        print(f"\n=== {b} ===", flush=True)
        cfg = DetectorConfig(backend=b, seed=a.seed)
        X = feats["clean"][b].astype(float)

        res, det = iid(X, y, split, cfg)
        iid_res[b] = res
        rel_iid[f"{b}: uncalibrated"] = (res["_p_raw"], y[te])
        rel_iid[f"{b}: calibrated"] = (res["_p"], y[te])
        print(f"  iid AUROC={res['discrimination']['auroc']:.3f}  "
              f"ECE {res['calibration_uncalibrated']['ece']:.3f} -> "
              f"{res['calibration_calibrated']['ece']:.3f}", flush=True)

        logo_res[b] = leave_one_group_out(X, y, groups, cfg, group_names=names,
                                          alphas=ALPHAS, verbose=True)
        rel_logo[f"{b}: uncalibrated"] = (logo_res[b]["_pooled_p_raw"], logo_res[b]["_pooled_y"])
        rel_logo[f"{b}: calibrated"] = (logo_res[b]["_pooled_p"], logo_res[b]["_pooled_y"])

        alphas_grid = np.linspace(0.02, 0.4, 20)
        curves[f"{b}, random split"] = repeated_coverage_curve(
            X, y, groups, cfg, alphas_grid, n_repeats=a.repeats, group_split=False)
        curves[f"{b}, generator-wise split"] = repeated_coverage_curve(
            X, y, groups, cfg, alphas_grid, n_repeats=a.repeats, group_split=True)

        # robustness: rows of the perturbed matrices line up with `held`
        pos = {int(i): k for k, i in enumerate(held)}
        rob[b] = {}
        clean_eval = evaluate_under_shift(det, X[te], y[te])
        rob[b]["clean"] = clean_eval
        for cond in PERTURBATIONS:
            Xp = feats[cond][b].astype(float)
            sel = lambda ix: Xp[[pos[int(i)] for i in ix]]  # noqa: E731
            rob[b][cond] = evaluate_under_shift(
                det, sel(te), y[te], sel(cal), y[cal], sel(conf), y[conf], alpha=0.10)
            r0, r1 = rob[b][cond]["clean_calibration"], rob[b][cond]["recalibrated"]
            print(f"  {cond:<14s} AUROC={r0['auroc']:.3f}  cov={r0['coverage']:.3f} "
                  f"-> recal {r1['coverage']:.3f}  size {r0['avg_set_size']:.2f} -> "
                  f"{r1['avg_set_size']:.2f}", flush=True)

    # ---- resolution control: every image resized + re-encoded the same way --- #
    ctrl_iid, ctrl_logo = {}, {}
    for cond in PREPROCESSING:
        for b in BACKENDS:
            print(f"\n=== {b}, {cond} ===", flush=True)
            cfg = DetectorConfig(backend=b, seed=a.seed)
            Xn = feats[cond][b].astype(float)
            res, _ = iid(Xn, y, split, cfg)
            ctrl_iid[b] = res
            print(f"  iid AUROC={res['discrimination']['auroc']:.3f}", flush=True)
            ctrl_logo[b] = leave_one_group_out(Xn, y, groups, cfg, group_names=names,
                                               alphas=ALPHAS, verbose=True)
    ctrl_name = next(iter(PREPROCESSING))

    # ---- figures --------------------------------------------------------- #
    plot_reliability(rel_iid, a.out / "reliability_iid.png",
                     title="GenImage-tiny, random split (seen generators)")
    plot_reliability(rel_logo, a.out / "reliability_logo.png",
                     title="GenImage-tiny, leave-one-generator-out (pooled)")
    plot_conformal_coverage(curves, a.out / "conformal_coverage.png",
                            alphas=np.linspace(0.02, 0.4, 20))
    plot_logo(logo_res, names, a.out / "logo.png")
    plot_robustness(rob, a.out / "robustness.png", alpha=0.10)
    plot_logo(ctrl_logo, names, a.out / f"logo_{ctrl_name}.png",
              title="Leave-one-generator-out after resolution normalisation (256x256, JPEG q95)")

    # ---- tables ---------------------------------------------------------- #
    L = ["## In-distribution (random split, test n=%d)" % len(te), "",
         "| backend | AUROC | accuracy | ECE uncal | ECE cal | Brier | calibrator | "
         "cov@0.90 | real | fake | set size | abstain |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for b, r in iid_res.items():
        c = r["conformal"]["alpha=0.1"]
        L.append(row([b, r["discrimination"]["auroc"], r["discrimination"]["accuracy"],
                      r["calibration_uncalibrated"]["ece"], r["calibration_calibrated"]["ece"],
                      r["calibration_calibrated"]["brier"], r["calibrator"],
                      c["empirical_coverage"], c["coverage_real"], c["coverage_fake"],
                      c["avg_set_size"], c["frac_abstain"]]))
    L += ["", "## Leave-one-generator-out (pooled + per fold)", "",
          "| backend | pooled AUROC | mean AUROC | pooled ECE uncal | pooled ECE cal | "
          "mean cov@0.90 | min cov@0.90 | mean set size |",
          "|---|---|---|---|---|---|---|---|"]
    for b, s in logo_res.items():
        ms, po = s["mean_std"], s["pooled"]
        covs = [f["conformal"]["alpha=0.1"]["empirical_coverage"] for f in s["per_fold"]]
        L.append(row([b, po["discrimination"]["auroc"], ms["discrimination.auroc"]["mean"],
                      po["calibration_uncalibrated"]["ece"], po["calibration_calibrated"]["ece"],
                      ms["conformal|alpha=0.1|empirical_coverage"]["mean"], min(covs),
                      ms["conformal|alpha=0.1|avg_set_size"]["mean"]]))
    L += ["", "| held-out generator | " + " | ".join(
        f"{b} AUROC | {b} ECE | {b} cov@0.90 | {b} set size" for b in logo_res)
        + " | size-only AUROC |",
        "|---" * (1 + 4 * len(logo_res) + 1) + "|"]
    for k, g in enumerate(names):
        vals = [g]
        for b, s in logo_res.items():
            f = s["per_fold"][k]
            c = f["conformal"]["alpha=0.1"]
            vals += [f["discrimination"]["auroc"], f["calibration_calibrated"]["ece"],
                     c["empirical_coverage"], c["avg_set_size"]]
        vals.append(report["size_baseline"]["logo_auroc"][g])
        L.append(row(vals))
    L += ["", "## Robustness (model fitted on clean images; alpha=0.10)", "",
          "| backend | condition | AUROC | ECE | cov (clean cal) | real | fake | "
          "set size | cov (recal) | set size (recal) | ECE (recal) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for b, conds in rob.items():
        for cond, r in conds.items():
            r0, r1 = r["clean_calibration"], r.get("recalibrated")
            L.append(row([b, cond, r0["auroc"], r0["ece"], r0["coverage"],
                          r0["coverage_real"], r0["coverage_fake"], r0["avg_set_size"],
                          r1["coverage"] if r1 else "-", r1["avg_set_size"] if r1 else "-",
                          r1["ece"] if r1 else "-"]))
    sb = report["size_baseline"]
    L += ["", f"Size-only baseline (width, height): random-split AUROC "
          f"{sb['iid_auroc']:.3f}, leave-one-generator-out mean AUROC "
          f"{np.mean(list(sb['logo_auroc'].values())):.3f}"]
    L += ["", f"## Resolution control ({ctrl_name}: all images resized to 256 short side, "
          "centre-cropped 256x256, JPEG q95)", "",
          "| backend | iid AUROC | iid ECE cal | iid cov@0.90 | iid set size | "
          "LOGO pooled AUROC | LOGO mean AUROC | LOGO pooled ECE cal | LOGO mean cov@0.90 | "
          "LOGO min cov@0.90 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for b in BACKENDS:
        r, s_ = ctrl_iid[b], ctrl_logo[b]
        c = r["conformal"]["alpha=0.1"]
        covs = [f["conformal"]["alpha=0.1"]["empirical_coverage"] for f in s_["per_fold"]]
        L.append(row([b, r["discrimination"]["auroc"], r["calibration_calibrated"]["ece"],
                      c["empirical_coverage"], c["avg_set_size"],
                      s_["pooled"]["discrimination"]["auroc"],
                      s_["mean_std"]["discrimination.auroc"]["mean"],
                      s_["pooled"]["calibration_calibrated"]["ece"],
                      s_["mean_std"]["conformal|alpha=0.1|empirical_coverage"]["mean"],
                      min(covs)]))
    L += ["", "| held-out generator | " + " | ".join(
        f"{b} AUROC | {b} cov@0.90" for b in BACKENDS) + " |",
        "|---" * (1 + 2 * len(BACKENDS)) + "|"]
    for k, g in enumerate(names):
        vals = [g]
        for b in BACKENDS:
            f = ctrl_logo[b]["per_fold"][k]
            vals += [f["discrimination"]["auroc"],
                     f["conformal"]["alpha=0.1"]["empirical_coverage"]]
        L.append(row(vals))
    (a.out / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    report.update(iid=iid_res, logo=logo_res, robustness=rob,
                  resolution_control={"preprocessing": ctrl_name, "iid": ctrl_iid,
                                      "logo": ctrl_logo},
                  coverage_curves={k: {kk: np.asarray(vv).tolist() for kk, vv in v.items()}
                                   for k, v in curves.items()})
    write_report(report, a.out / "benchmark.json")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
