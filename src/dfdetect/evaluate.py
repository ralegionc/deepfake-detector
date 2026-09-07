"""Metrics, plots and the leave-one-source-out evaluation protocol."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)

from .calibration import calibration_report, reliability_curve
from .conformal import (
    coverage_report,
    risk_coverage_curve,
    selective_threshold_for_risk,
)

__all__ = [
    "discrimination_metrics",
    "leave_one_group_out",
    "plot_reliability",
    "plot_risk_coverage",
    "plot_conformal_coverage",
    "coverage_curve",
    "repeated_coverage_curve",
    "plot_spectra",
    "write_report",
    "format_summary",
]


def discrimination_metrics(p_fake, labels, threshold: float = 0.5) -> dict:
    p = np.asarray(p_fake, dtype=float).ravel()
    y = np.asarray(labels).astype(int)
    pred = (p >= threshold).astype(int)
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "n": int(len(y)),
    }
    if len(np.unique(y)) == 2:
        out["auroc"] = float(roc_auc_score(y, p))
        out["average_precision"] = float(average_precision_score(y, p))
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        out.update(
            tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
            tpr=float(tp / max(tp + fn, 1)),     # fakes caught
            fpr=float(fp / max(fp + tn, 1)),     # real photos wrongly accused
        )
    else:
        out["auroc"] = float("nan")
        out["average_precision"] = float("nan")
    return out


# --------------------------------------------------------------------------- #
# leave-one-group-out protocol
# --------------------------------------------------------------------------- #
def leave_one_group_out(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    config,
    group_names: list[str] | None = None,
    alphas=(0.05, 0.10, 0.20),
    verbose: bool = True,
) -> dict:
    """Leave-one-group-out CV: every fold tests on an entirely unseen source.

    Within a fold the remaining groups are split again into train / calibrate /
    conformalise, still group-wise where possible. This is deliberately the
    pessimistic protocol -- a random split over patches of the same photo, or
    over images from the same generator, inflates every number here by a large
    margin, and that inflation is the single most common flaw in published
    deepfake-detection results.
    """
    from .model import DeepfakeDetector

    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if len(uniq) < 3:
        raise ValueError("leave-one-group-out needs at least 3 groups")

    names = group_names or [str(g) for g in uniq]
    folds = []
    rng = np.random.default_rng(config.seed)

    for held in uniq:
        te = np.flatnonzero(groups == held)
        rest_groups = rng.permutation(np.array([g for g in uniq if g != held]))

        # Allocate groups to train / cal / conf by *sample count*, not group
        # count. Groups differ wildly in size, so "one group for calibration"
        # can mean eight points -- too few to estimate a conformal quantile at
        # alpha=0.05 at all (the smallest certifiable alpha is 1/(n+1)).
        sizes = {g: int((groups == g).sum()) for g in rest_groups}
        total = sum(sizes.values())
        want_cal, want_conf = 0.2 * total, 0.2 * total
        cal_g, conf_g, tr_g = [], [], []
        acc_cal = acc_conf = 0.0
        for g in rest_groups:
            if acc_cal < want_cal:
                cal_g.append(g)
                acc_cal += sizes[g]
            elif acc_conf < want_conf:
                conf_g.append(g)
                acc_conf += sizes[g]
            else:
                tr_g.append(g)
        if not tr_g:  # pathological: too few groups to make three parts
            tr_g = cal_g[:1]
            cal_g = cal_g[1:] or conf_g[:1]

        tr = np.flatnonzero(np.isin(groups, tr_g))
        cal = np.flatnonzero(np.isin(groups, cal_g))
        conf = np.flatnonzero(np.isin(groups, conf_g))

        det = DeepfakeDetector(config)
        det.fit(X[tr], y[tr], X[cal], y[cal], X[conf], y[conf], verbose=False)
        res = det.evaluate(X[te], y[te], alphas=alphas)
        res["held_out_group"] = names[int(np.flatnonzero(uniq == held)[0])]
        res["n_train"], res["n_cal"], res["n_conf"], res["n_test"] = (
            len(tr), len(cal), len(conf), len(te)
        )
        res["_p"] = det.predict_proba(X[te]).tolist()
        res["_p_raw"] = det._raw_proba(X[te]).tolist()
        res["_y"] = y[te].tolist()
        folds.append(res)
        if verbose:
            d = res["discrimination"]
            c = res["calibration_calibrated"]
            print(
                f"  fold hold-out={res['held_out_group']:<24s} "
                f"n={res['n_test']:4d}  AUROC={d['auroc']:.3f}  "
                f"acc={d['accuracy']:.3f}  ECE={c['ece']:.3f}"
            )

    # Pool predictions across folds: every point is predicted exactly once by a
    # model that never saw its source, so the pooled metrics are honest.
    p_all = np.concatenate([f["_p"] for f in folds])
    p_raw_all = np.concatenate([f["_p_raw"] for f in folds])
    y_all = np.concatenate([f["_y"] for f in folds])

    summary = {
        "n_folds": len(folds),
        "pooled": {
            "discrimination": discrimination_metrics(p_all, y_all),
            "calibration_uncalibrated": calibration_report(p_raw_all, y_all),
            "calibration_calibrated": calibration_report(p_all, y_all),
            "risk_coverage_aurc": float(risk_coverage_curve(p_all, y_all)["aurc"][0]),
            "selective@risk_0.05": selective_threshold_for_risk(p_all, y_all, 0.05),
            "selective@risk_0.10": selective_threshold_for_risk(p_all, y_all, 0.10),
        },
        "per_fold": [],
        "mean_std": {},
        "_per_fold_pred": [(np.asarray(f["_p"]), np.asarray(f["_y"])) for f in folds],
        "_pooled_p": p_all,
        "_pooled_p_raw": p_raw_all,
        "_pooled_y": y_all,
    }

    keys = [
        ("discrimination", "auroc"),
        ("discrimination", "accuracy"),
        ("discrimination", "balanced_accuracy"),
        ("calibration_uncalibrated", "ece"),
        ("calibration_calibrated", "ece"),
        ("calibration_calibrated", "brier"),
        ("calibration_calibrated", "nll"),
    ]
    for a, b in keys:
        v = np.array([f[a][b] for f in folds], dtype=float)
        v = v[np.isfinite(v)]
        summary["mean_std"][f"{a}.{b}"] = {
            "mean": float(v.mean()) if v.size else float("nan"),
            "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        }
    # NOTE: '|' rather than '.' as the separator -- the alpha keys themselves
    # contain dots ("alpha=0.05"), so a dot-joined key cannot be parsed back.
    for key in folds[0]["conformal"]:
        for metric in ("empirical_coverage", "coverage_real", "coverage_fake",
                       "avg_set_size", "frac_abstain", "frac_empty",
                       "selective_accuracy", "selective_coverage"):
            v = np.array(
                [f["conformal"][key].get(metric, np.nan) for f in folds], dtype=float
            )
            v = v[np.isfinite(v)]
            summary["mean_std"][f"conformal|{key}|{metric}"] = {
                "mean": float(v.mean()) if v.size else float("nan"),
                "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            }

    for f in folds:
        summary["per_fold"].append({k: v for k, v in f.items() if not k.startswith("_")})
    return summary


# --------------------------------------------------------------------------- #
# plots
# --------------------------------------------------------------------------- #
def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_reliability(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    path: str | Path,
    title: str = "Reliability diagram",
    counts: np.ndarray | None = None,
) -> Path:
    """``curves``: {label: (probs, labels)} -> overlaid reliability diagram."""
    plt = _mpl()
    fig, (ax, axh) = plt.subplots(
        2, 1, figsize=(7.0, 7.2), height_ratios=[3, 1], sharex=True
    )
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="perfect calibration")
    ax.fill_between([0, 1], [0, 1], [1, 1], color="tab:red", alpha=0.05)
    ax.fill_between([0, 1], [0, 0], [0, 1], color="tab:blue", alpha=0.05)
    ax.text(0.55, 0.94, "under-confident", fontsize=7, color="tab:red", alpha=0.8)
    ax.text(0.72, 0.05, "over-confident", fontsize=7, color="tab:blue", alpha=0.8)

    for name, (p, y) in curves.items():
        rc = reliability_curve(p, y, n_bins=12)
        # Only join bins with enough samples to be meaningful; a line drawn
        # through a 2-point bin looks like evidence and is not.
        m = rc.bin_counts >= max(5, int(0.01 * len(y)))
        line, = ax.plot(rc.bin_confidence[m], rc.bin_accuracy[m], "-", lw=1.6, label=name)
        if m.any():
            ax.scatter(
                rc.bin_confidence[m], rc.bin_accuracy[m],
                s=12 + 130 * rc.bin_counts[m] / max(rc.bin_counts.max(), 1),
                color=line.get_color(), alpha=0.75, zorder=3,
            )
        rep = calibration_report(p, y, n_boot=200)
        ax.plot([], [], " ", label=f"    ECE={rep['ece']:.3f}  Brier={rep['brier']:.3f}")
        axh.hist(np.asarray(p), bins=np.linspace(0, 1, 25), alpha=0.45,
                 color=line.get_color(), label=name)

    ax.set_ylabel("observed frequency of 'fake'")
    ax.set_title(title + "\n(marker area = number of samples in the bin)", fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
    ax.grid(alpha=0.25)
    axh.set_xlabel("predicted P(fake)")
    axh.set_ylabel("count")
    axh.grid(alpha=0.25)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_risk_coverage(p_fake, labels, path: str | Path, per_fold=None) -> Path:
    """Risk-coverage curve.

    ``per_fold``, if given, is a list of ``(probs, labels)`` -- one per CV fold.
    Each fold's curve is computed separately and then averaged on a common
    coverage grid. This matters: confidence scores from *different* fitted
    models are not on a common scale, so pooling their predictions and sorting
    by confidence compares apples to oranges and produces a curve with
    meaningless non-monotone jumps. The pooled curve is still drawn, faintly,
    to show the difference.
    """
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(6.6, 4.4))

    if per_fold:
        grid = np.linspace(0.05, 1.0, 60)
        curves = []
        for p, y in per_fold:
            if len(np.unique(y)) < 2 or len(y) < 10:
                continue
            rc = risk_coverage_curve(p, y)
            curves.append(np.interp(grid, rc["coverage"], rc["risk"]))
        if curves:
            arr = np.stack(curves)
            m, s = arr.mean(0), arr.std(0) / np.sqrt(len(arr))
            ax.plot(grid, m, lw=2.2, color="tab:blue",
                    label=f"mean over {len(arr)} folds")
            ax.fill_between(grid, np.maximum(m - 2 * s, 0.0), m + 2 * s,
                            color="tab:blue", alpha=0.18)

    rc = risk_coverage_curve(p_fake, labels)
    ax.plot(rc["coverage"], rc["risk"], lw=1.2, color="gray", alpha=0.7,
            label=f"pooled across folds (AURC={rc['aurc'][0]:.3f}) -- see docstring")
    base = float(np.mean((np.asarray(p_fake) >= 0.5) != np.asarray(labels)))
    ax.axhline(base, color="k", ls="--", lw=1, label=f"full-coverage error = {base:.3f}")
    for r, col in ((0.05, "tab:orange"), (0.10, "tab:green")):
        s = selective_threshold_for_risk(p_fake, labels, r)
        if s["achievable"]:
            ax.plot([s["coverage"]], [s["realised_risk"]], "o", ms=8, color=col,
                    label=f"risk<={r:.0%} at {s['coverage']:.0%} coverage")
    ax.set_xlabel("coverage (fraction of images the model answers on)")
    ax.set_ylabel("selective error rate")
    ax.set_title("Risk-coverage: does confidence actually rank errors?\n"
                 "(a useful signal falls to the left; a useless one is flat)",
                 fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def coverage_curve(conformal, p_fake, labels, alphas) -> dict[str, np.ndarray]:
    """Coverage / set-size as a function of alpha, for one fitted conformal."""
    cov, cov_r, cov_f, size = [], [], [], []
    for a in alphas:
        rep = coverage_report(conformal, p_fake, labels, alpha=float(a))
        cov.append(rep["empirical_coverage"])
        cov_r.append(rep.get("coverage_real", np.nan))
        cov_f.append(rep.get("coverage_fake", np.nan))
        size.append(rep["avg_set_size"])
    return {
        "coverage": np.asarray(cov),
        "coverage_real": np.asarray(cov_r),
        "coverage_fake": np.asarray(cov_f),
        "size": np.asarray(size),
    }


def repeated_coverage_curve(
    X, y, groups, config, alphas, n_repeats: int = 25, group_split: bool = False
) -> dict[str, np.ndarray]:
    """Average coverage curves over repeated train/cal/conf/test splits.

    The conformal guarantee is *marginal over the draw of the calibration set*,
    so a single split with a small test fold says almost nothing: with ~50 test
    points the binomial standard error on coverage is around 4 points, which is
    larger than most of the effects being looked at. Averaging over repeats is
    what actually tests the claim.
    """
    from .model import DeepfakeDetector, split_indices

    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    acc: list[dict[str, np.ndarray]] = []
    for s in range(n_repeats):
        cfg = replace_seed(config, s)
        try:
            tr, cal, conf, te = split_indices(
                len(y), groups if group_split else None, (0.45, 0.25, 0.2, 0.1), seed=s
            )
            det = DeepfakeDetector(cfg).fit(
                X[tr], y[tr], X[cal], y[cal], X[conf], y[conf], verbose=False
            )
            acc.append(coverage_curve(det.conformal, det.predict_proba(X[te]), y[te], alphas))
        except Exception:
            continue
    if not acc:
        raise RuntimeError("no successful repeats")
    out = {k: np.nanmean(np.stack([a[k] for a in acc]), axis=0) for k in acc[0]}
    out["n_repeats"] = np.array([len(acc)])
    out["coverage_se"] = np.nanstd(
        np.stack([a["coverage"] for a in acc]), axis=0
    ) / np.sqrt(len(acc))
    return out


def replace_seed(config, seed: int):
    from dataclasses import replace

    return replace(config, seed=seed)


def plot_conformal_coverage(series: dict, path: str | Path, alphas=None) -> Path:
    """Empirical coverage and mean set size against the target ``1 - alpha``.

    ``series`` maps a label to a dict from :func:`coverage_curve` or
    :func:`repeated_coverage_curve`. Passing two series -- one where
    calibration and test are exchangeable, one where the test split is an
    entirely unseen source -- makes the central caveat visible: the coverage
    guarantee is a theorem *given exchangeability*, and a domain shift is
    exactly the assumption violation it does not survive.
    """
    plt = _mpl()
    alphas = np.asarray(alphas if alphas is not None else np.linspace(0.02, 0.4, 20))
    target = 1 - alphas

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax.plot(target, target, "k--", lw=1.2, label="target (the guarantee)")

    for i, (name, cur) in enumerate(series.items()):
        style = "o-" if i == 0 else "x-"
        line, = ax.plot(target, cur["coverage"], style, ms=4, lw=1.8,
                        label=f"{name} (marginal)")
        c = line.get_color()
        if "coverage_se" in cur:
            se = cur["coverage_se"]
            ax.fill_between(target, cur["coverage"] - 2 * se, cur["coverage"] + 2 * se,
                            color=c, alpha=0.15)
        ax.plot(target, cur["coverage_real"], "--", lw=1, alpha=0.55, color=c,
                label=f"{name}: class 'real'")
        ax.plot(target, cur["coverage_fake"], ":", lw=1.2, alpha=0.55, color=c,
                label=f"{name}: class 'fake'")
        ax2.plot(target, cur["size"], style, ms=4, lw=1.8, color=c, label=name)

    ax.set_xlabel("target coverage  (1 - alpha)")
    ax.set_ylabel("empirical coverage")
    ax.set_title("Conformal coverage validity\n(on or above the dashed line = guarantee held)",
                 fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)

    ax2.axhline(1.0, color="k", ls=":", lw=1)
    ax2.set_xlabel("target coverage  (1 - alpha)")
    ax2.set_ylabel("mean prediction-set size")
    ax2.set_title(
        "Cost of the guarantee\n"
        "2.0 = always abstains | 1.0 = always decides | <1.0 = some empty (OOD) sets",
        fontsize=11,
    )
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_spectra(images, labels, path: str | Path) -> Path:
    """Mean radial power spectrum per class -- the physical basis of the model."""
    plt = _mpl()
    from .features.forensic import PATCH_SIZE, radial_power_spectrum
    from .features.forensic import _as_float_rgb, _center_crop, _luma  # noqa: PLC2701

    y = np.asarray(labels).astype(int)
    curves = {}
    rng = np.random.default_rng(0)
    for cls, name in ((0, "real"), (1, "synthetic")):
        idx = np.flatnonzero(y == cls)
        if idx.size > 250:  # sample across sources, not just the first few
            idx = np.sort(rng.choice(idx, 250, replace=False))
        if idx.size == 0:
            continue
        profs = [
            radial_power_spectrum(_luma(_center_crop(_as_float_rgb(images[i]), PATCH_SIZE)))
            for i in idx
        ]
        curves[name] = np.stack(profs)

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for name, arr in curves.items():
        x = np.linspace(0, 1, arr.shape[1])
        m, s = arr.mean(0), arr.std(0)
        ax.plot(x, m, lw=2, label=f"{name} (n={len(arr)})")
        ax.fill_between(x, m - s, m + s, alpha=0.18)
    ax.set_xlabel("normalised spatial frequency  (1.0 = Nyquist)")
    ax.set_ylabel("mean log10 power (relative to DC band)")
    ax.set_title("Azimuthally-averaged power spectrum by class")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def write_report(summary: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(_clean(summary), fh, indent=2)
    return path


def format_summary(summary: dict) -> str:
    """Human-readable console summary of a LOGO run."""
    ms = summary["mean_std"]
    pooled = summary["pooled"]
    L = []
    L.append("=" * 74)
    L.append(f"LEAVE-ONE-SOURCE-OUT CROSS-VALIDATION  ({summary['n_folds']} folds)")
    L.append("=" * 74)

    def row(label, key, fmt="{:.3f}"):
        d = ms.get(key)
        if d is None:
            return
        L.append(f"  {label:<44s} {fmt.format(d['mean'])} +/- {fmt.format(d['std'])}")

    L.append("\nDISCRIMINATION (mean +/- std across folds)")
    row("AUROC", "discrimination.auroc")
    row("accuracy", "discrimination.accuracy")
    row("balanced accuracy", "discrimination.balanced_accuracy")

    L.append("\nCALIBRATION")
    row("ECE before calibration", "calibration_uncalibrated.ece")
    row("ECE after  calibration", "calibration_calibrated.ece")
    row("Brier", "calibration_calibrated.brier")
    row("NLL", "calibration_calibrated.nll")

    cu = pooled["calibration_uncalibrated"]
    cc = pooled["calibration_calibrated"]
    L.append("\n  pooled over all folds:")
    L.append(
        f"    ECE {cu['ece']:.4f} [{cu['ece_lo']:.4f}, {cu['ece_hi']:.4f}]  ->  "
        f"{cc['ece']:.4f} [{cc['ece_lo']:.4f}, {cc['ece_hi']:.4f}]   (95% bootstrap CI)"
    )
    L.append(
        f"    Brier decomposition: reliability={cc['reliability']:.4f}  "
        f"resolution={cc['resolution']:.4f}  uncertainty={cc['uncertainty']:.4f}"
    )

    L.append("\nCONFORMAL PREDICTION SETS")
    keys_c = sorted(
        {k.split("|")[1] for k in ms if k.startswith("conformal|")},
        key=lambda s: float(s.split("=")[1]),
    )
    for key in keys_c:
        tgt = 1 - float(key.split("=")[1])
        cov = ms.get(f"conformal|{key}|empirical_coverage", {})
        cr = ms.get(f"conformal|{key}|coverage_real", {})
        cf = ms.get(f"conformal|{key}|coverage_fake", {})
        sz = ms.get(f"conformal|{key}|avg_set_size", {})
        ab = ms.get(f"conformal|{key}|frac_abstain", {})
        em = ms.get(f"conformal|{key}|frac_empty", {})
        sa = ms.get(f"conformal|{key}|selective_accuracy", {})
        L.append(f"  {key}  (target coverage {tgt:.2f})")
        L.append(
            f"    coverage  marginal={cov.get('mean', float('nan')):.3f}  "
            f"real={cr.get('mean', float('nan')):.3f}  "
            f"fake={cf.get('mean', float('nan')):.3f}"
        )
        L.append(
            f"    set size={sz.get('mean', float('nan')):.3f}   "
            f"abstain={ab.get('mean', float('nan')):.3f}   "
            f"empty/OOD={em.get('mean', float('nan')):.3f}   "
            f"acc|decided={sa.get('mean', float('nan')):.3f}"
        )

    # Per-fold table. The interesting column is `abstain`: on a source the
    # model has never seen, does the uncertainty layer notice?
    if summary.get("per_fold"):
        akey = "alpha=0.1" if "alpha=0.1" in summary["per_fold"][0]["conformal"] else None
        if akey:
            L.append(f"\nPER-FOLD BREAKDOWN (conformal at {akey})")
            L.append(
                f"  {'held-out source':<24s}{'AUROC':>7s}{'acc':>7s}"
                f"{'ECE':>7s}{'abstain':>9s}{'coverage':>10s}{'acc|decided':>13s}"
            )
            for f in summary["per_fold"]:
                c = f["conformal"][akey]
                flag = "" if c["empirical_coverage"] >= 1 - 0.1 - 0.05 else "  <- coverage broken"
                L.append(
                    f"  {f['held_out_group']:<24s}"
                    f"{f['discrimination']['auroc']:>7.3f}"
                    f"{f['discrimination']['accuracy']:>7.3f}"
                    f"{f['calibration_calibrated']['ece']:>7.3f}"
                    f"{c['frac_abstain']:>9.3f}"
                    f"{c['empirical_coverage']:>10.3f}"
                    f"{c['selective_accuracy']:>13.3f}{flag}"
                )
            L.append(
                "  Coverage below the target marks a source where exchangeability with\n"
                "  the calibration split fails -- the conformal guarantee is conditional\n"
                "  on that assumption and does not survive a genuine domain shift."
            )

    L.append("\nSELECTIVE PREDICTION (pooled)")
    L.append(f"  AURC (lower better)                          {pooled['risk_coverage_aurc']:.4f}")
    for r in ("selective@risk_0.05", "selective@risk_0.10"):
        s = pooled[r]
        if s["achievable"]:
            L.append(
                f"  {r:<44s} {s['coverage']:.1%} of images at {s['realised_risk']:.1%} error"
            )
        else:
            L.append(f"  {r:<44s} not achievable at any coverage")
    L.append("=" * 74)
    return "\n".join(L)
