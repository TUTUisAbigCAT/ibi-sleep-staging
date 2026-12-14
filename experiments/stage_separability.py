r"""Does a generator's Deep (or W, REM) look like the real one, as far as a window's heart rate goes?

  python experiments/stage_separability.py --folds FOLDS/folds.json --real REAL \
      --generated gen=".../ppg50n1n2_fold{fold}_best/ibi_elgendi_local_fix/night_npz" \
                  deepx2=".../ppg50n1n2_fold{fold}_deepx2/ibi_elgendi_local_fix/night_npz" \
      [--stage Deep] [--context 2] [--output out.json]

Adding generated Deep only helps if its windows carry what tells real Deep from Light. Per window (at least
--min-samples valid samples): mean IBI, log SD and log RMSSD (window_level_diagnosis.window_measures), and the
same three averaged over the usable windows within --context rows (the neighbourhood). Each is normalised per
night by the night's median and MAD over all its usable windows: no stage labels, so the same on test nights.

1. Within the night: per participant with at least --min-windows windows of both, the AUC of each feature for
   --stage against Light (> 0.5: higher in --stage); mean over participants, and mean |AUC - 0.5| (directions can
   differ between people). Real nights against each generated set (a participant's night from the first fold
   whose folder has it).
2. Train on generated, test on real: per fold, a class-balanced logistic regression on the six features, trained
   on the fold's training participants (real, generated, real + generated), tested on the fold's real test
   nights: AUC and balanced accuracy, mean +- SD over folds. Generated near real -> its windows carry the real
   signal; near 0.5 -> they do not. Also --stage's share of all usable training windows (before class weights).
3. Stretched nights (epoch_index repeated; generate_stretched_nights.py): --stage windows that are new repeats
   against the first copies (with --reuse, the plain nights' windows), per feature; AUC near 0.5 = the repeats
   look like the originals.
A fold whose folder is missing is left out of 2 for that set (e.g. while generation runs). Reads only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np

from calibrate_generated import neighbourhood_mean
from window_level_diagnosis import window_measures

BASE = ("mean", "log_sd", "log_rmssd")
FEATURES = BASE + tuple(f"{name}_ctx" for name in BASE)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--generated", nargs="+", required=True, metavar="NAME=PATTERN",
                        help="generated night folders with {fold}, e.g. gen=.../night_npz")
    parser.add_argument("--stage", choices=("W", "Deep", "REM"), default="Deep", help="compared with Light")
    parser.add_argument("--context", type=int, default=2, help="rows on each side for the neighbourhood features")
    parser.add_argument("--min-samples", type=int, default=125)
    parser.add_argument("--min-windows", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    args.sources = []
    for spec in args.generated:
        name, sep, pattern = spec.partition("=")
        if not sep or not name or "{fold}" not in pattern or name in ("real",) or "+" in name:
            parser.error(f"--generated {spec!r}: give NAME=PATTERN with {{fold}} (NAME not 'real', no '+')")
        args.sources.append((name, pattern))
    if args.context < 0:
        parser.error("--context must be >= 0")
    return args


def night_features(path, min_samples, context):
    """{x [m, 6] normalised features, names [m] class names, new [m] repeat of an earlier epoch_index} over the
    night's usable windows, or None."""
    index, names, m = window_measures(path, min_samples)
    raw = np.column_stack([m["mean"], np.log(np.maximum(m["sd"], 1.0)), np.log(np.maximum(m["rmssd"], 1.0))])
    ok = np.isfinite(raw).all(1) & (names != "")
    if ok.sum() < 10:
        return None
    rows = np.arange(len(names))
    near = np.column_stack([neighbourhood_mean(raw[:, j], ok, rows, context) for j in range(len(BASE))])
    x = np.column_stack([raw, near])[ok]
    centre = np.median(x, 0)
    spread = np.median(np.abs(x - centre), 0) * 1.4826
    x = (x - centre) / np.where(spread > 0, spread, 1.0)
    new = np.zeros(len(names), bool)
    seen = set()
    for k, e in enumerate(index.tolist()):
        new[k] = e in seen
        seen.add(e)
    return dict(x=x, names=names[ok], new=new[ok])


def average_ranks(values):
    order = np.argsort(values, kind="mergesort")
    _, start, counts = np.unique(values[order], return_index=True, return_counts=True)
    ranks = np.empty(len(values))
    ranks[order] = np.repeat(start + (counts + 1) / 2.0, counts)
    return ranks


def auc(positive, negative):
    """P(positive > negative), ties half; nan when one side is empty."""
    positive, negative = np.asarray(positive, float), np.asarray(negative, float)
    if not positive.size or not negative.size:
        return float("nan")
    ranks = average_ranks(np.concatenate([positive, negative]))
    return float((ranks[: positive.size].sum() - positive.size * (positive.size + 1) / 2)
                 / (positive.size * negative.size))


def fit_logistic(x, y, l2=1e-3, iterations=50):
    """Class-balanced logistic regression (Newton steps); returns (centre, scale, coefficients)."""
    centre, scale = x.mean(0), x.std(0)
    scale = np.where(scale > 0, scale, 1.0)
    z = np.column_stack([np.ones(len(x)), (x - centre) / scale])
    share = y.mean()
    weight = np.where(y == 1, 0.5 / share, 0.5 / (1 - share))
    penalty = l2 * len(y) * np.diag(np.r_[0.0, np.ones(z.shape[1] - 1)])
    beta = np.zeros(z.shape[1])
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-np.clip(z @ beta, -30, 30)))
        gradient = z.T @ (weight * (p - y)) + penalty @ beta
        hessian = (z * (weight * p * (1 - p))[:, None]).T @ z + penalty
        step = np.linalg.solve(hessian, gradient)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return centre, scale, beta


def predict(model, x):
    centre, scale, beta = model
    z = np.column_stack([np.ones(len(x)), (x - centre) / scale])
    return 1 / (1 + np.exp(-np.clip(z @ beta, -30, 30)))


def pairs(nights, stage):
    """Features and labels (1 = stage, 0 = Light) of the stage and Light windows of these nights."""
    xs, ys = [], []
    for f in nights:
        keep = (f["names"] == stage) | (f["names"] == "Light")
        xs.append(f["x"][keep])
        ys.append((f["names"][keep] == stage).astype(float))
    if not xs:
        return np.zeros((0, len(FEATURES))), np.zeros(0)
    return np.concatenate(xs), np.concatenate(ys)


def summary(values):
    v = np.array([x for x in values if np.isfinite(x)])
    if not v.size:
        return dict(n=0, mean=None, sd=None)
    return dict(n=int(v.size), mean=float(v.mean()), sd=float(v.std()))


def main(argv=None):
    args = parse_args(argv)
    folds = json.loads(args.folds.read_text(encoding="utf-8"))["folds"]
    stage, min_w = args.stage, args.min_windows
    cache = {}

    def features(path):
        key = str(path)
        if key not in cache:
            cache[key] = night_features(path, args.min_samples, args.context) if path.is_file() else None
        return cache[key]

    def folder(pattern, fold):
        return Path(pattern.format(fold=fold["fold"])).expanduser()

    real_dir = args.real.expanduser()
    real_paths = sorted(real_dir.glob("*.npz"))
    names = ["real"] + [n for n, _ in args.sources]
    within = {n: {f: [] for f in FEATURES} for n in names}
    repeats = {n: {f: [] for f in FEATURES} for n, _ in args.sources}
    found = {n: 0 for n, _ in args.sources}

    def within_night(f, out):
        if f is None:
            return
        pos, neg = f["names"] == stage, f["names"] == "Light"
        if pos.sum() < min_w or neg.sum() < min_w:
            return
        for j, feat in enumerate(FEATURES):
            out[feat].append(auc(f["x"][pos, j], f["x"][neg, j]))

    for real_path in real_paths:
        within_night(features(real_path), within["real"])
        for name, pattern in args.sources:
            path = next((folder(pattern, f) / real_path.name for f in folds
                         if (folder(pattern, f) / real_path.name).is_file()), None)
            if path is None:
                continue
            found[name] += 1
            f = features(path)
            within_night(f, within[name])
            if f is not None:
                new, old = (f["names"] == stage) & f["new"], (f["names"] == stage) & ~f["new"]
                if new.sum() >= min_w and old.sum() >= min_w:
                    for j, feat in enumerate(FEATURES):
                        repeats[name][feat].append(auc(f["x"][new, j], f["x"][old, j]))

    sets = ["real"] + [n for n, _ in args.sources] + [f"real+{n}" for n, _ in args.sources]
    probe = {s: dict(auc=[], balanced_accuracy=[], share=[], folds=[]) for s in sets}
    for fold in folds:
        test = [f for f in (features(real_dir / f"{s}.npz") for s in fold["test"]) if f is not None]
        x_test, y_test = pairs(test, stage)
        if y_test.sum() < min_w or (1 - y_test).sum() < min_w:
            continue
        real_train = [f for f in (features(real_dir / f"{s}.npz") for s in fold["train"]) if f is not None]
        train = {"real": real_train}
        for name, pattern in args.sources:
            d = folder(pattern, fold)
            if not d.is_dir():
                continue
            gen = [f for f in (features(d / f"{s}.npz") for s in fold["train"]) if f is not None]
            if gen:
                train[name], train[f"real+{name}"] = gen, real_train + gen
        for s, nights in train.items():
            x, y = pairs(nights, stage)
            if y.sum() < min_w or (1 - y).sum() < min_w:
                continue
            p = predict(fit_logistic(x, y), x_test)
            hit = (p >= 0.5).astype(float)
            probe[s]["auc"].append(auc(p[y_test == 1], p[y_test == 0]))
            probe[s]["balanced_accuracy"].append(
                float((hit[y_test == 1].mean() + (1 - hit[y_test == 0]).mean()) / 2))
            probe[s]["share"].append(float(sum((f["names"] == stage).sum() for f in nights)
                                           / sum(len(f["names"]) for f in nights)))
            probe[s]["folds"].append(int(fold["fold"]))

    result = dict(settings=dict(stage=stage, context=args.context, min_samples=args.min_samples, min_windows=min_w,
                                generated=dict(args.sources)),
                  participants=len(real_paths), generated_found=found, within_night={}, probe={}, repeats={})
    print(f"{len(real_paths)} real nights; generated found: {found}")
    print(f"\n== 1. {stage} vs Light within each night: AUC per feature, mean over participants "
          f"(> 0.5: higher in {stage}) [mean |AUC - 0.5|]")
    print(f"{'feature':14s}" + "".join(f"{n:>26s}" for n in names))
    for feat in FEATURES:
        line = f"{feat:14s}"
        for n in names:
            v = np.array(within[n][feat])
            v = v[np.isfinite(v)]
            entry = dict(n=int(v.size), auc=float(v.mean()) if v.size else None,
                         separation=float(np.abs(v - 0.5).mean()) if v.size else None)
            result["within_night"].setdefault(n, {})[feat] = entry
            line += (f"{entry['auc']:9.3f} [{entry['separation']:.3f}] (n={entry['n']:2d})"
                     if v.size else f"{'-':>26s}")
        print(line)

    print(f"\n== 2. logistic regression {stage} vs Light, trained per fold on the training participants, tested on the"
          f" fold's real test nights (mean ± SD over folds)")
    print(f"{'trained on':22s}{'folds':>6s}{stage + ' share':>12s}{'AUC':>16s}{'balanced acc':>18s}")
    for s in sets:
        entry = {k: summary(probe[s][k]) for k in ("auc", "balanced_accuracy", "share")}
        entry["folds"] = probe[s]["folds"]
        result["probe"][s] = entry
        if not entry["folds"]:
            print(f"{s:22s}{'0':>6s}")
            continue
        a, b, sh = entry["auc"], entry["balanced_accuracy"], entry["share"]
        print(f"{s:22s}{len(entry['folds']):6d}{sh['mean']:11.1%} {a['mean']:9.3f} ± {a['sd']:.3f}"
              f"{b['mean']:11.3f} ± {b['sd']:.3f}")

    shown = False
    for n, _ in args.sources:
        if not repeats[n][FEATURES[0]]:
            continue
        if not shown:
            print(f"\n== 3. stretched nights: new {stage} repeats vs first copies, AUC per feature"
                  " (about 0.5 = alike), mean over nights")
            shown = True
        print(f"-- {n}")
        for feat in FEATURES:
            v = np.array(repeats[n][feat])
            v = v[np.isfinite(v)]
            result["repeats"].setdefault(n, {})[feat] = dict(n=int(v.size), auc=float(v.mean()) if v.size else None)
            print(f"  {feat:14s}{v.mean():9.3f} (n={v.size})")
    if args.output is not None:
        args.output.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"\nwritten: {args.output}")
    return result


if __name__ == "__main__":
    main()
