r"""What does a generator miss in the heart rate of each 30-s window? Stage contrasts and a split of the level.

  python experiments/window_level_diagnosis.py --folds FOLDS/folds.json --real REAL \
      --generated gen=".../ppg50n1n2_fold{fold}_best/ibi_elgendi_local_fix/night_npz" [more NAME=PATTERN] \
      [--trend-epochs 21] [--min-samples 125] [--output out.json]

Calibrating generated windows to the real windows' mean and SD (calibrate_generated.py) helps the classifier a lot;
--smooth 21 asks whether correcting only the generator's 10-min error does the same. This tells, without training,
where the rest of the error sits. Per window (at least --min-samples valid samples, IBI > 0): mean IBI and SD of
the 25 Hz samples, and RMSSD of its beats (runs of one value in the step signal, at least 3). Stages: W, Light
(N1, N2), Deep (N3), REM. Each participant's generated night is the one of the first fold whose folder has it,
matched to the real night by epoch_index.

1. Stage contrasts: per participant and measure, W, Deep and REM minus Light (at least --min-windows windows
   each), taken from a regression of the window values on the stages and on cosine terms of the time of night
   down to a period of --trend-hours: Deep comes early and REM late, so without this the slow course of the night
   mixes into the contrasts. Real and generated; mean +- SEM over participants, generated / real, and the
   correlation over participants (does the generator know this person's contrast?).
2. The real window means split per night by the same regression: slow (the cosine terms, periods of
   --trend-hours and longer), stage (the stage terms), then what is left split into medium (its mean over the
   windows within (--trend-epochs - 1) / 2 epochs: 10 min to 2 h, not explained by the stage) and rest (shorter:
   short events, noise). SD in ms of each part and its share of the variance.
3. The generator's error (generated minus real window mean) split the same way, as RMS ms and share of the
   squared error: --smooth 21 corrects about slow + medium; stage-dependent means wrong stage contrasts; rest is
   what only window-by-window information (or conditions on short events) could fix.
Reads only.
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

EPOCH = 750
CLASSES = {0: "W", 1: "Light", 2: "Light", 3: "Deep", 4: "REM"}
CONTRASTS = ("W", "Deep", "REM")
MEASURES = ("mean", "sd", "rmssd")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--generated", nargs="+", required=True, metavar="NAME=PATTERN",
                        help="generated night folders with {fold}, e.g. gen=.../night_npz")
    parser.add_argument("--trend-epochs", type=int, default=21)
    parser.add_argument("--min-samples", type=int, default=125)
    parser.add_argument("--min-windows", type=int, default=5)
    parser.add_argument("--trend-hours", type=float, default=2.0, help="shortest period of the night's course")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    args.sources = []
    for spec in args.generated:
        name, sep, pattern = spec.partition("=")
        if not sep or not name or "{fold}" not in pattern:
            parser.error(f"--generated {spec!r}: give NAME=PATTERN with {{fold}}")
        args.sources.append((name, pattern))
    if args.trend_epochs < 1 or args.trend_epochs % 2 == 0:
        parser.error("--trend-epochs must be odd")
    return args


def window_measures(path, min_samples):
    """epoch_index [n], class names [n], and mean / sd / rmssd per window in ms (nan where too few samples)."""
    with np.load(path, allow_pickle=True) as z:
        data = np.asarray(z["data"], dtype=np.float64).reshape(-1)
        index = np.asarray(z["epoch_index"], dtype=np.int64)
        stages = np.asarray(z["stages"]).reshape(-1)
    n = min(index.size, data.size // EPOCH)
    windows = data[: n * EPOCH].reshape(n, EPOCH)
    codes = stages[: n * EPOCH][::EPOCH].astype(int)
    out = {m: np.full(n, np.nan) for m in MEASURES}
    for k, w in enumerate(windows):
        valid = w[w > 0]
        if valid.size < min_samples:
            continue
        out["mean"][k] = valid.mean() * 1000
        out["sd"][k] = valid.std() * 1000
        beats = valid[np.concatenate([[True], np.diff(valid) != 0])]
        if beats.size >= 3:
            out["rmssd"][k] = np.sqrt(np.mean(np.diff(beats) ** 2)) * 1000
    names = np.array([CLASSES.get(c, "") for c in codes])
    return index[:n], names, out


def stage_contrasts(names, values, index, min_windows, period_epochs):
    """{class: its coefficient minus Light's} of one night, from least squares on stage indicators and cosine
    terms of the time of night (periods of period_epochs and longer)."""
    out = {name: np.nan for name in CONTRASTS}
    ok = np.isfinite(values) & (names != "")
    if (ok & (names == "Light")).sum() < min_windows:
        return out
    t = index[ok].astype(np.float64)
    span = max(t.max() - t.min(), 1.0)
    x = (t - t.min()) / span
    terms = max(1, int(np.ceil(2 * span / period_epochs)))
    columns, used = [], []
    for name in CONTRASTS:
        indicator = (names[ok] == name).astype(np.float64)
        if indicator.sum() >= min_windows:
            columns.append(indicator)
            used.append(name)
    basis = [np.ones_like(x)] + [np.cos(np.pi * k * x) for k in range(1, terms + 1)]
    design = np.column_stack(columns + basis)
    if design.shape[0] <= design.shape[1]:
        return out
    coef = np.linalg.lstsq(design, values[ok], rcond=None)[0]
    for j, name in enumerate(used):
        out[name] = float(coef[j])
    return out


def split(values, names, index, half, period_epochs, min_windows):
    """values = slow + stage + medium + rest on the usable windows (nan elsewhere), or None."""
    ok = np.isfinite(values) & (names != "")
    if ok.sum() < 3 * min_windows:
        return None
    t = index[ok].astype(np.float64)
    span = max(t.max() - t.min(), 1.0)
    x = (t - t.min()) / span
    terms = max(1, int(np.ceil(2 * span / period_epochs)))
    indicators = [(names[ok] == name).astype(np.float64) for name in CONTRASTS
                  if (names[ok] == name).sum() >= min_windows]
    basis = [np.ones_like(x)] + [np.cos(np.pi * k * x) for k in range(1, terms + 1)]
    design = np.column_stack(indicators + basis)
    if design.shape[0] <= design.shape[1]:
        return None
    coef = np.linalg.lstsq(design, values[ok], rcond=None)[0]
    k = len(indicators)
    parts = {}
    stage = np.column_stack(indicators) @ coef[:k] if k else np.zeros(ok.sum())
    slow = np.column_stack(basis) @ coef[k:]
    left = values[ok] - stage - slow
    medium = neighbourhood_mean(left, np.ones(left.size, bool), index[ok], half)
    for name, part in (("slow", slow), ("stage", stage), ("medium", medium), ("rest", left - medium)):
        full = np.full(values.size, np.nan)
        full[ok] = part
        parts[name] = full
    parts["ok"] = ok
    return parts


def summary(values):
    v = np.array([x for x in values if np.isfinite(x)])
    if not v.size:
        return dict(n=0, mean=None, sem=None)
    return dict(n=int(v.size), mean=float(v.mean()), sem=float(v.std() / np.sqrt(v.size)) if v.size > 1 else 0.0)


def main(argv=None):
    args = parse_args(argv)
    folds = json.loads(args.folds.read_text(encoding="utf-8"))["folds"]
    half = (args.trend_epochs - 1) // 2
    period = args.trend_hours * 120                                  # epochs
    contrasts = {src: {m: {c: [] for c in CONTRASTS} for m in MEASURES} for src in ["real"] + [n for n, _ in args.sources]}
    part_names = ("slow", "stage", "medium", "rest")
    real_parts = {k: [] for k in ("total",) + part_names}
    gen_parts = {name: {k: [] for k in ("total",) + part_names} for name, _ in args.sources}
    found = {name: 0 for name, _ in args.sources}
    real_paths = sorted(args.real.expanduser().glob("*.npz"))
    for real_path in real_paths:
        index, names, real = window_measures(real_path, args.min_samples)
        for m in MEASURES:
            for c, v in stage_contrasts(names, real[m], index, args.min_windows, period).items():
                contrasts["real"][m][c].append(v)
        parts = split(real["mean"], names, index, half, period, args.min_windows)
        if parts is not None:
            ok = parts["ok"]
            real_parts["total"].append(np.var(real["mean"][ok]))
            for k in part_names:
                real_parts[k].append(np.var(parts[k][ok]))
        for name, pattern in args.sources:
            path = next((Path(pattern.format(fold=f["fold"])).expanduser() / real_path.name for f in folds
                         if (Path(pattern.format(fold=f["fold"])).expanduser() / real_path.name).is_file()), None)
            if path is None:
                for m in MEASURES:
                    for c in CONTRASTS:
                        contrasts[name][m][c].append(np.nan)
                continue
            found[name] += 1
            g_index, g_names, gen = window_measures(path, args.min_samples)
            row = {int(e): k for k, e in enumerate(g_index)}
            take = np.array([row.get(int(e), -1) for e in index])
            aligned = {m: np.where(take >= 0, gen[m][np.maximum(take, 0)], np.nan) for m in MEASURES}
            for m in MEASURES:
                for c, v in stage_contrasts(names, aligned[m], index, args.min_windows, period).items():
                    contrasts[name][m][c].append(v)
            error = aligned["mean"] - real["mean"]
            parts = split(error, names, index, half, period, args.min_windows)
            if parts is not None:
                ok = parts["ok"]
                gen_parts[name]["total"].append(np.mean(error[ok] ** 2))
                for k in part_names:
                    gen_parts[name][k].append(np.mean(parts[k][ok] ** 2))

    result = dict(settings=dict(trend_epochs=args.trend_epochs, trend_hours=args.trend_hours, min_samples=args.min_samples,
                                min_windows=args.min_windows, generated=dict(args.sources)),
                  participants=len(real_paths), generated_found=found, contrasts={}, real_level={}, generator_error={})
    print(f"{len(real_paths)} real nights; generated found: {found}")
    print("\n== 1. stage contrasts (minus Light, the night's slow course removed; mean ± SEM over participants)")
    units = dict(mean="mean IBI ms (+ = slower heart)", sd="window SD ms", rmssd="RMSSD ms")
    for m in MEASURES:
        print(f"-- {units[m]}")
        print(f"{'':10s}" + "".join(f"{src:>20s}" for src in contrasts)
              + "".join(f"{name + '/real':>12s}{'corr':>7s}" for name, _ in args.sources))
        for c in CONTRASTS:
            line = f"{c + '-Light':10s}"
            stats = {src: summary(contrasts[src][m][c]) for src in contrasts}
            for src in contrasts:
                s = stats[src]
                line += f"{s['mean']:12.1f} ± {s['sem']:4.1f} " if s["n"] else f"{'-':>20s}"
            for name, _ in args.sources:
                r, g = np.array(contrasts["real"][m][c]), np.array(contrasts[name][m][c])
                pair = np.isfinite(r) & np.isfinite(g)
                ratio = (stats[name]["mean"] / stats["real"]["mean"]
                         if stats[name]["n"] and stats["real"]["n"] and stats["real"]["mean"] else np.nan)
                corr = float(np.corrcoef(r[pair], g[pair])[0, 1]) if pair.sum() > 2 else np.nan
                line += f"{ratio:12.2f}{corr:7.2f}"
                result["contrasts"].setdefault(name, {}).setdefault(m, {})[c] = dict(
                    generated=stats[name], real=stats["real"], ratio=ratio, correlation=corr)
            print(line)

    def rms(values):
        return float(np.sqrt(np.mean(values))) if values else float("nan")

    total = np.mean(real_parts["total"]) if real_parts["total"] else np.nan
    labels = dict(total="all", slow=f"slow (>= {args.trend_hours:g} h)", stage="stage",
                  medium=f"medium ({args.trend_epochs // 2} min - {args.trend_hours:g} h, not stage)",
                  rest=f"rest (< {args.trend_epochs // 2} min: short events, noise)")
    print("\n== 2. real window mean IBI per night: SD ms (share of the variance)")
    for part in ("total",) + part_names:
        share = np.mean(real_parts[part]) / total if part != "total" and real_parts[part] else 1.0
        print(f"  {labels[part]:40s} {rms(real_parts[part]):6.1f} ms ({share:.0%})")
        result["real_level"][part] = dict(sd_ms=rms(real_parts[part]), share=float(share))
    print("\n== 3. generator error (generated minus real window mean): RMS ms (share of the squared error);"
          " --smooth 21 fixes about slow + medium")
    for name, _ in args.sources:
        parts = gen_parts[name]
        tot = np.mean(parts["total"]) if parts["total"] else np.nan
        print(f"-- {name}")
        for part in ("total",) + part_names:
            label = labels[part] + (" -- wrong stage contrasts" if part == "stage" else "")
            share = np.mean(parts[part]) / tot if part != "total" and parts[part] else 1.0
            print(f"  {label:58s} {rms(parts[part]):6.1f} ms ({share:.0%})")
            result["generator_error"].setdefault(name, {})[part] = dict(rms_ms=rms(parts[part]), share=float(share))
    if args.output is not None:
        args.output.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"\nwritten: {args.output}")
    return result


if __name__ == "__main__":
    main()
