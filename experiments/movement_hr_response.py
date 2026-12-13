r"""Does the heart react to wrist movement, in real and in generated nights? Movement-locked IBI averages.

  python experiments/movement_hr_response.py --folds FOLDS/folds.json --real REAL --acc ACC \
      --generated ".../ppg50n1n2_fold{fold}_best/ibi_elgendi_local_fix/night_npz" \
      [--onset-mg 40] [--quiet-mg 10] [--quiet-s 30] [--window-s 60] [--plot movement_hr.png] [--output out.json]

The question behind it: would ACC as a generator condition add something? Only if real IBI follows movement in a
way the generated nights (conditioned on stages and events, not on movement) miss.

Per participant, on the PSG grid (1 s resolution): wrist activity in mg (acc_inputs.py: | |a| - 5-s baseline |,
per-second mean) from the ACC file (extract_acc.py), the IBI per second (mean of the valid samples, IBI > 0) of the
real night and of a generated night of the same participant (the first fold whose generated folder has it; matched
by epoch_index, so the same seconds of the same night).
  movement onset   a second with activity >= --onset-mg after --quiet-s seconds all below --quiet-mg, with
                   --window-s seconds of data on both sides; onsets at least --window-s apart
  sleep onsets     the subset with no Wake second in the 30 s before and after: movements inside sleep, so a
                   change of IBI is not just a change of stage
  control          as many random quiet seconds per participant (same rules, and no movement in the next 10 s,
                   same sleep rule) on the real night: what the averaging alone produces
Per onset: IBI(t) - mean IBI over [-30, -5] s before it, in ms (negative = faster heart). Averaged per
participant, then over participants (mean +- SEM). Reported per source (real, generated, control) for all onsets
and for sleep onsets: the curve at a few lags, its minimum over 0..20 s (the heart-rate peak) and the share of
real seconds with a valid IBI (movement artefacts lose beats). Reads only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modeling"))

import numpy as np

import acc_inputs

EPOCH = 750
FS = 25
SECONDS = 30
LAGS = (-30, -10, 0, 5, 10, 15, 20, 30, 60)
BASELINE = (-30, -5)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True, help="folder of real night NPZ files")
    parser.add_argument("--acc", type=Path, required=True, help="folder of extract_acc.py files")
    parser.add_argument("--generated", required=True, help="folder pattern of generated nights with {fold}")
    parser.add_argument("--onset-mg", type=float, default=40.0)
    parser.add_argument("--quiet-mg", type=float, default=10.0)
    parser.add_argument("--quiet-s", type=int, default=30)
    parser.add_argument("--window-s", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if "{fold}" not in args.generated:
        parser.error("--generated needs {fold}")
    if args.window_s < -BASELINE[0] or args.window_s < max(LAGS):
        parser.error(f"--window-s must be at least {max(-BASELINE[0], max(LAGS))}")
    return args


def night_seconds(path):
    """epoch_index [n], stages [n], IBI per second [n, 30] in s (nan without a valid sample)."""
    with np.load(path, allow_pickle=True) as z:
        data = np.asarray(z["data"], dtype=np.float64).reshape(-1)
        index = np.asarray(z["epoch_index"], dtype=np.int64)
        stages = np.asarray(z["stages"]).reshape(-1)[::EPOCH].astype(int)
    n = min(index.size, data.size // EPOCH)
    ibi = data[: n * EPOCH].reshape(n, SECONDS, FS)
    valid = np.isfinite(ibi) & (ibi > 0)
    count = valid.sum(axis=2)
    per_second = np.where(count > 0, np.where(valid, ibi, 0).sum(axis=2) / np.maximum(count, 1), np.nan)
    return index[:n], stages[:n], per_second


def on_grid(index, values, start, length):
    """Per-epoch rows [n, 30] placed on a 1-s grid from epoch `start`, nan elsewhere."""
    out = np.full(length * SECONDS, np.nan)
    for e, row in zip(index, values):
        k = int(e) - start
        if 0 <= k < length:
            out[k * SECONDS:(k + 1) * SECONDS] = row
    return out


def participant_series(sid, real_path, gen_path, acc_dir):
    index, stages, real = night_seconds(real_path)
    start, length = int(index.min()), int(index.max() - index.min() + 1)
    features, position = acc_inputs.participant(acc_dir, sid)
    rows = [e for e in range(start, start + length) if e in position]
    mg = 10.0 * np.expm1(features[[position[e] for e in rows], :, 0].astype(np.float64))      # back to mg
    activity = on_grid(rows, mg.reshape(len(rows), SECONDS, FS).mean(axis=2), start, length)
    series = dict(activity=activity, real=on_grid(index, real, start, length),
                  stage=on_grid(index, np.repeat(stages[:, None], SECONDS, axis=1).astype(float), start, length))
    if gen_path is not None:
        g_index, _, gen = night_seconds(gen_path)
        series["generated"] = on_grid(g_index, gen, start, length)
    return series


def find_onsets(series, args, rng):
    """(onsets, sleep onsets, control seconds, sleep control seconds) of one night."""
    act, stage = series["activity"], series["stage"]
    w, q = args.window_s, args.quiet_s
    known = np.isfinite(act)
    loud = known & (act >= args.onset_mg)
    calm = known & (act < args.quiet_mg)
    calm_run = np.convolve(calm.astype(int), np.ones(q, int), mode="full")[:act.size]   # calm seconds in [t-q+1, t]
    onsets, candidates = [], []
    last = -10 ** 9
    for t in range(max(w, q), act.size - w):
        if not np.isfinite(series["real"][t - w:t + w + 1]).any():
            continue
        if not np.isfinite(stage[t - w:t + w + 1]).all():
            continue
        quiet_before = calm_run[t - 1] == q
        if loud[t] and quiet_before and t - last >= w:
            onsets.append(t)
            last = t
        elif quiet_before and calm[t:t + 10].all():
            candidates.append(t)

    def asleep(t):
        return bool((stage[t - 30:t + 31] > 0).all())

    sleep = [t for t in onsets if asleep(t)]
    picked = rng.choice(candidates, size=min(len(onsets), len(candidates)), replace=False) if candidates else []
    sleep_candidates = [t for t in candidates if asleep(t)]
    sleep_picked = (rng.choice(sleep_candidates, size=min(len(sleep), len(sleep_candidates)), replace=False)
                    if sleep_candidates else [])
    return onsets, sleep, sorted(int(t) for t in picked), sorted(int(t) for t in sleep_picked)


def locked(ibi, times, w):
    """[events, 2w+1] IBI change in ms from the [-30, -5] s baseline, and validity."""
    curves, valid = [], []
    for t in times:
        seg = ibi[t - w:t + w + 1]
        base = np.nanmean(seg[w + BASELINE[0]:w + BASELINE[1] + 1]) if np.isfinite(
            seg[w + BASELINE[0]:w + BASELINE[1] + 1]).any() else np.nan
        curves.append((seg - base) * 1000.0)
        valid.append(np.isfinite(seg))
    return np.array(curves).reshape(len(times), 2 * w + 1), np.array(valid).reshape(len(times), 2 * w + 1)


def summarize(per_participant, w):
    """Mean +- SEM over participants of their mean curves."""
    curves = np.array([c for c in per_participant if c is not None and np.isfinite(c).any()])
    if not curves.size:
        return None
    with np.errstate(all="ignore"):
        mean = np.nanmean(curves, axis=0)
        sem = np.nanstd(curves, axis=0) / np.sqrt(np.isfinite(curves).sum(axis=0).clip(min=1))
    lag = np.arange(-w, w + 1)
    window = (lag >= 0) & (lag <= 20)
    k = int(np.nanargmin(np.where(window, mean, np.nan)))
    return dict(participants=int(len(curves)), mean=mean, sem=sem,
                at={int(l): float(mean[w + l]) for l in LAGS},
                peak_ms=float(mean[k]), peak_lag_s=int(lag[k]), peak_sem=float(sem[k]),
                mean_0_15_ms=float(np.nanmean(mean[w:w + 16])))


def main(argv=None):
    args = parse_args(argv)
    folds = json.loads(args.folds.read_text(encoding="utf-8"))["folds"]
    gen_dirs = [Path(args.generated.format(fold=f["fold"])).expanduser() for f in folds]
    gen_dirs = [d for d in gen_dirs if d.is_dir()]
    if not gen_dirs:
        raise SystemExit(f"no generated folder for {args.generated}")
    rng = np.random.default_rng(args.seed)
    w = args.window_s
    groups = {key: [] for key in ("real", "generated", "control", "real_sleep", "generated_sleep", "control_sleep")}
    valid_after = []
    counts = dict(participants=0, with_generated=0, onsets=0, sleep_onsets=0)
    activity_all = []
    for real_path in sorted(args.real.expanduser().glob("*.npz")):
        sid = acc_inputs.subject_of(real_path.stem)
        gen_path = next((d / real_path.name for d in gen_dirs if (d / real_path.name).is_file()), None)
        series = participant_series(sid, real_path, gen_path, args.acc)
        activity_all.append(series["activity"][np.isfinite(series["activity"]) & (series["stage"] > 0)])
        onsets, sleep, control, sleep_control = find_onsets(series, args, rng)
        counts["participants"] += 1
        counts["with_generated"] += gen_path is not None
        counts["onsets"] += len(onsets)
        counts["sleep_onsets"] += len(sleep)
        for suffix, times, ctrl in (("", onsets, control), ("_sleep", sleep, sleep_control)):
            if not times:
                continue
            curves, valid = locked(series["real"], times, w)
            groups["real" + suffix].append(np.nanmean(curves, axis=0) if np.isfinite(curves).any() else None)
            if suffix == "":
                valid_after.append(valid.mean(axis=0))
            if "generated" in series:
                g, _ = locked(series["generated"], times, w)
                groups["generated" + suffix].append(np.nanmean(g, axis=0) if np.isfinite(g).any() else None)
            if len(ctrl):
                c, _ = locked(series["real"], ctrl, w)
                groups["control" + suffix].append(np.nanmean(c, axis=0) if np.isfinite(c).any() else None)
    sleep_activity = np.concatenate(activity_all) if activity_all else np.array([])
    percentiles = {p: round(float(np.percentile(sleep_activity, p)), 1) for p in (50, 75, 90, 95, 99, 99.9)} \
        if sleep_activity.size else {}
    summary = {k: summarize(v, w) for k, v in groups.items()}
    valid = np.mean(valid_after, axis=0) if valid_after else None

    print(f"participants {counts['participants']} (generated night for {counts['with_generated']}), "
          f"onsets {counts['onsets']}, inside sleep {counts['sleep_onsets']}")
    print(f"activity during sleep (mg, per second) percentiles: {percentiles}")
    print("IBI change from the [-30, -5] s baseline, ms (negative = faster heart); mean over participants")
    header = f"{'':18s} {'n':>4s} " + " ".join(f"{('t' + format(l, '+d')):>7s}" for l in LAGS) + \
        f" {'peak 0-20 s':>17s} {'mean 0-15':>9s}"
    for title, keys in (("all onsets", ("real", "generated", "control")),
                        ("inside sleep", ("real_sleep", "generated_sleep", "control_sleep"))):
        print(f"\n== {title}\n{header}")
        for key in keys:
            s = summary[key]
            if s is None:
                print(f"{key:18s}    -")
                continue
            print(f"{key:18s} {s['participants']:4d} " + " ".join(f"{s['at'][l]:7.1f}" for l in LAGS)
                  + f" {s['peak_ms']:7.1f}±{s['peak_sem']:.1f} @{s['peak_lag_s']:2d}s {s['mean_0_15_ms']:9.1f}")
    if valid is not None:
        print("\nreal seconds with a valid IBI around onsets: "
              + " ".join(f"t{l:+d} {valid[w + l]:.2f}" for l in (-30, 0, 5, 10, 20)))

    plt = None
    if args.plot is not None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("no matplotlib here: no plot (the numbers above and --output are complete)")
    if plt is not None:
        lag = np.arange(-w, w + 1)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, (title, keys) in zip(axes, (("All movement onsets", ("real", "generated", "control")),
                                            ("Onsets inside sleep", ("real_sleep", "generated_sleep",
                                                                     "control_sleep")))):
            for key, color in zip(keys, ("#1f5fa8", "#d95f02", "#8c8c8c")):
                s = summary[key]
                if s is None:
                    continue
                label = key.replace("_sleep", "") + f" (n={s['participants']})"
                ax.plot(lag, s["mean"], color=color, lw=2, label=label)
                ax.fill_between(lag, s["mean"] - s["sem"], s["mean"] + s["sem"], color=color, alpha=0.2, lw=0)
            ax.axvline(0, color="k", lw=0.8, ls=":")
            ax.axhline(0, color="k", lw=0.8)
            ax.set_title(title)
            ax.set_xlabel("seconds from movement onset")
            ax.legend(frameon=False, fontsize=9)
        axes[0].set_ylabel("IBI change from baseline (ms)\nnegative = faster heart")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"plot: {args.plot}")

    result = dict(settings=dict(onset_mg=args.onset_mg, quiet_mg=args.quiet_mg, quiet_s=args.quiet_s, window_s=w,
                                generated=args.generated, seed=args.seed),
                  counts=counts, sleep_activity_percentiles=percentiles,
                  valid_ibi_share=None if valid is None else valid.round(3).tolist(),
                  summary={k: None if s is None else dict(s, mean=np.round(s["mean"], 2).tolist(),
                                                           sem=np.round(s["sem"], 2).tolist())
                           for k, s in summary.items()})
    if args.output is not None:
        args.output.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"written: {args.output}")
    return result


if __name__ == "__main__":
    main()
