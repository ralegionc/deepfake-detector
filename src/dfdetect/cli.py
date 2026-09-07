"""Command line interface.

    dfdetect demo                          # end-to-end run on the bundled corpus
    dfdetect train --real-dir R --fake-dir F --out artifacts/model.pkl
    dfdetect evaluate --model artifacts/model.pkl --real-dir R --fake-dir F
    dfdetect predict --model artifacts/model.pkl image1.jpg image2.png
    dfdetect backends
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .calibration import build_calibrator, calibration_report
from .model import DeepfakeDetector, DetectorConfig, split_indices


# --------------------------------------------------------------------------- #
def _config_from_args(a) -> DetectorConfig:
    return DetectorConfig(
        backend=a.backend,
        patch_size=a.patch_size,
        calibrator=a.calibrator,
        conformal=a.conformal,
        alpha=a.alpha,
        seed=a.seed,
    )


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--backend", default="forensic",
                   help="forensic (no downloads) | resnet50 | clip")
    p.add_argument("--patch-size", type=int, default=128)
    p.add_argument("--calibrator", default="auto",
                   choices=["auto", "temperature", "platt", "isotonic", "identity"],
                   help="auto selects by held-out ECE inside the calibration split")
    p.add_argument("--conformal", default="mondrian", choices=["mondrian", "split"])
    p.add_argument("--alpha", type=float, default=0.10,
                   help="conformal error rate; sets are valid at 1-alpha coverage")
    p.add_argument("--seed", type=int, default=0)


# --------------------------------------------------------------------------- #
def cmd_demo(args) -> int:
    from .data.demo import build_demo_corpus
    from .evaluate import (
        format_summary,
        leave_one_group_out,
        plot_conformal_coverage,
        plot_reliability,
        plot_risk_coverage,
        plot_spectra,
        repeated_coverage_curve,
        write_report,
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("Building demo corpus (real camera patches + simulated generator artifacts)...")
    corpus = build_demo_corpus(
        patch_size=args.patch_size,
        stride=args.stride,
        max_per_source=args.max_per_source,
        seed=args.seed,
    )
    print(corpus.summary())

    print(f"\nExtracting {args.backend} features...")
    cfg = _config_from_args(args)
    det = DeepfakeDetector(cfg)
    X = det.extract(corpus.images, progress=True)
    print(f"  feature matrix: {X.shape}")

    print("\nLeave-one-source-out cross-validation:")
    summary = leave_one_group_out(
        X, corpus.labels, corpus.sources, cfg,
        group_names=corpus.source_names, alphas=(0.05, 0.10, 0.20),
    )
    print()
    print(format_summary(summary))

    # Calibrator comparison on pooled out-of-fold predictions.
    p_raw = summary["_pooled_p_raw"]
    y = summary["_pooled_y"]
    print("\nCALIBRATOR COMPARISON (pooled out-of-fold, fitted on a held-out half)")
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(y))
    fit_i, ev_i = perm[: len(perm) // 2], perm[len(perm) // 2 :]
    curves = {}
    comparison = {}
    for name in ("identity", "temperature", "platt", "isotonic", "auto"):
        cal = build_calibrator(name).fit(p_raw[fit_i], y[fit_i])
        p_ev = cal.transform(p_raw[ev_i])
        rep = calibration_report(p_ev, y[ev_i], n_boot=300)
        comparison[name] = rep
        label = {"identity": "uncalibrated"}.get(name, name)
        if name == "auto":
            label = f"auto -> chose '{cal.choice_}'"
            comparison["auto_choice"] = cal.choice_
            comparison["auto_scores"] = cal.scores_
        else:
            curves[label] = (p_ev, y[ev_i])   # 'auto' duplicates its winner
        print(
            f"  {label:<14s} ECE={rep['ece']:.4f} "
            f"[{rep['ece_lo']:.4f},{rep['ece_hi']:.4f}]  "
            f"adaptive-ECE={rep['ece_adaptive']:.4f}  "
            f"Brier={rep['brier']:.4f}  NLL={rep['nll']:.4f}"
        )
    summary["calibrator_comparison"] = comparison

    print("\nWriting plots...")
    plot_reliability(curves, outdir / "reliability.png",
                     title="Reliability: pooled out-of-fold predictions")
    plot_risk_coverage(summary["_pooled_p"], y, outdir / "risk_coverage.png",
                       per_fold=summary["_per_fold_pred"])
    plot_spectra(corpus.images, corpus.labels, outdir / "spectra.png")

    # Coverage validity, averaged over repeated splits so the curve is not
    # dominated by the binomial noise of a single ~50-point test fold.
    #   (a) random point-level split -> cal and test ARE exchangeable
    #   (b) group-wise split         -> test is an entirely unseen source
    # Only (b) estimates deployment performance; (a) exists to show the
    # machinery is correct when its assumption holds, so the gap in (b) is
    # attributable to the shift rather than to a bug.
    y_all = corpus.labels
    alphas = np.linspace(0.02, 0.4, 20)
    print("  (averaging coverage over repeated splits...)")
    series = {
        "exchangeable (random split)": repeated_coverage_curve(
            X, y_all, corpus.sources, cfg, alphas, n_repeats=25, group_split=False),
        "shifted (unseen source)": repeated_coverage_curve(
            X, y_all, corpus.sources, cfg, alphas, n_repeats=25, group_split=True),
    }
    plot_conformal_coverage(series, outdir / "conformal_coverage.png", alphas)
    summary["coverage_validity"] = {
        k: {kk: vv.tolist() for kk, vv in v.items()} for k, v in series.items()
    }
    summary["coverage_validity"]["target"] = (1 - alphas).tolist()

    tr, cal_i, conf_i, te = split_indices(
        len(y_all), corpus.sources, (0.5, 0.2, 0.2, 0.1), seed=args.seed
    )
    final = DeepfakeDetector(cfg).fit(
        X[tr], y_all[tr], X[cal_i], y_all[cal_i], X[conf_i], y_all[conf_i],
        verbose=False,
    )

    model_path = Path(args.model_out)
    final.save(model_path)
    write_report(summary, outdir / "demo_report.json")
    print(f"  {outdir / 'reliability.png'}")
    print(f"  {outdir / 'risk_coverage.png'}")
    print(f"  {outdir / 'spectra.png'}")
    print(f"  {outdir / 'conformal_coverage.png'}")
    print(f"  {outdir / 'demo_report.json'}")
    print(f"  {model_path}  (model)")

    print("\nExample verdicts on held-out patches:")
    picks = list(te[:2]) + list(te[-2:])
    for i, v in zip(picks, final.report(X[picks])):
        truth = "real" if corpus.labels[i] == 0 else "fake"
        print(f"\n[ground truth: {truth}]")
        print(str(v))

    print(
        "\nNOTE: the 'fake' class here is *simulated* generator artifacts, not real "
        "\ngenerative-model output. These numbers validate the pipeline, not the model."
        "\nRun `dfdetect train --real-dir ... --fake-dir ...` on a real corpus for "
        "\nresults you can quote."
    )
    return 0


def cmd_train(args) -> int:
    from .data.loaders import load_real_fake_dirs
    from .evaluate import plot_reliability, plot_risk_coverage, write_report

    ds = load_real_fake_dirs(args.real_dir, args.fake_dir, args.limit_per_class, args.seed)
    print(ds.summary())

    cfg = _config_from_args(args)
    det = DeepfakeDetector(cfg)
    print(f"\nExtracting {args.backend} features from {len(ds)} images...")
    X = det.extract(ds.load(progress=True), progress=True)
    y = ds.labels

    use_groups = len(np.unique(ds.groups)) >= 4 and not args.no_group_split
    if use_groups:
        print(f"Splitting by source group ({len(np.unique(ds.groups))} groups) "
              "-- cross-generator evaluation.")
    else:
        print("Splitting at random (too few source groups for a group-wise split). "
              "Numbers will be optimistic relative to cross-generator performance.")
    tr, cal, conf, te = split_indices(
        len(y), ds.groups if use_groups else None, tuple(args.split), seed=args.seed
    )
    print(f"  train={len(tr)}  cal={len(cal)}  conf={len(conf)}  test={len(te)}")

    print("\nFitting...")
    det.fit(X[tr], y[tr], X[cal], y[cal], X[conf], y[conf])

    print("\nEvaluating on the held-out test split...")
    res = det.evaluate(X[te], y[te])
    print(json.dumps(_round(res), indent=2))

    out = Path(args.out)
    det.save(out)
    outdir = out.parent
    plot_reliability(
        {"uncalibrated": (det._raw_proba(X[te]), y[te]),
         f"calibrated ({getattr(det.calibrator, 'choice_', det.config.calibrator)})":
             (det.predict_proba(X[te]), y[te])},
        outdir / "reliability.png",
    )
    plot_risk_coverage(det.predict_proba(X[te]), y[te], outdir / "risk_coverage.png")
    write_report(res, outdir / "test_report.json")
    print(f"\nSaved model to {out}")
    print(f"Saved plots and report to {outdir}")
    return 0


def cmd_evaluate(args) -> int:
    from .data.loaders import load_real_fake_dirs

    det = DeepfakeDetector.load(args.model)
    ds = load_real_fake_dirs(args.real_dir, args.fake_dir, args.limit_per_class, args.seed)
    print(ds.summary())
    X = det.extract(ds.load(progress=True), progress=True)
    print(json.dumps(_round(det.evaluate(X, ds.labels)), indent=2))
    return 0


def cmd_predict(args) -> int:
    from .data.loaders import load_image

    det = DeepfakeDetector.load(args.model)
    paths = [Path(p) for p in args.images]
    missing = [p for p in paths if not p.exists()]
    if missing:
        print(f"error: file(s) not found: {', '.join(map(str, missing))}", file=sys.stderr)
        return 2

    images = [load_image(p) for p in paths]
    verdicts = det.report_images(images, alpha=args.alpha)
    if args.json:
        print(json.dumps(
            [{"path": str(p), **v.as_dict()} for p, v in zip(paths, verdicts)], indent=2
        ))
    else:
        for p, v in zip(paths, verdicts):
            print(f"\n{p}")
            print(str(v))
    return 0


def cmd_backends(args) -> int:
    from .features.backbone import available_backends

    avail = available_backends()
    print("Available feature backends in this environment:")
    for b in ("forensic", "resnet50", "clip"):
        mark = "yes" if b in avail else "no "
        print(f"  [{mark}] {b}")
    if "resnet50" not in avail:
        print("\nInstall torch for the deep backbones:")
        print("  pip install torch torchvision --index-url "
              "https://download.pytorch.org/whl/cpu")
    if "clip" not in avail:
        print("  pip install open_clip_torch   # for --backend clip")
    return 0


def _round(o, nd: int = 4):
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_round(v, nd) for v in o]
    if isinstance(o, (float, np.floating)):
        return round(float(o), nd)
    if isinstance(o, (int, np.integer)):
        return int(o)
    return o


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dfdetect",
        description="Calibrated deepfake detection with conformal prediction sets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", help="run the full pipeline on the bundled corpus")
    _add_model_args(d)
    d.add_argument("--outdir", default="reports")
    d.add_argument("--model-out", default="artifacts/demo_model.pkl")
    d.add_argument("--stride", type=int, default=64)
    d.add_argument("--max-per-source", type=int, default=40,
                   help="cap patches per source so one large photo cannot "
                        "dominate the pooled metrics")
    d.set_defaults(func=cmd_demo)

    t = sub.add_parser("train", help="train on your own real/ and fake/ folders")
    _add_model_args(t)
    t.add_argument("--real-dir", required=True)
    t.add_argument("--fake-dir", required=True)
    t.add_argument("--out", default="artifacts/model.pkl")
    t.add_argument("--limit-per-class", type=int, default=None)
    t.add_argument("--split", type=float, nargs=4, default=[0.5, 0.2, 0.2, 0.1],
                   metavar=("TRAIN", "CAL", "CONF", "TEST"))
    t.add_argument("--no-group-split", action="store_true",
                   help="force a random split even when source groups exist")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="evaluate a saved model on a dataset")
    e.add_argument("--model", required=True)
    e.add_argument("--real-dir", required=True)
    e.add_argument("--fake-dir", required=True)
    e.add_argument("--limit-per-class", type=int, default=None)
    e.add_argument("--seed", type=int, default=0)
    e.set_defaults(func=cmd_evaluate)

    pr = sub.add_parser("predict", help="score one or more images")
    pr.add_argument("--model", required=True)
    pr.add_argument("images", nargs="+")
    pr.add_argument("--alpha", type=float, default=None)
    pr.add_argument("--json", action="store_true")
    pr.set_defaults(func=cmd_predict)

    b = sub.add_parser("backends", help="list available feature backends")
    b.set_defaults(func=cmd_backends)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
