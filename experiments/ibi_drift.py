r"""Does a generator drift over the night? Window-level IBI of generated vs real nights, by hour and by stage.

  python experiments/ibi_drift.py --folds FOLDS/folds.json --real REAL \
      --generated independent=".../ppg50n1n2_fold{fold}_best/ibi_elgendi_local_fix/night_npz" \
                  neighbour=".../ppg50ctx_fold{fold}_self_e20/ibi_elgendi_local_fix/night_npz" [--hours 9]

For every generator (name=folder pattern with {fold}), every fold and every generated night: per 30-s window
the mean and SD of the valid IBI samples (IBI > 0, at least 125 of 750) of the generated and of the real night.
The hour of a window is its time since the night's first window (epoch_index x 30 s). Per hour, over all
windows of all nights:
  |offset|       mean |generated mean IBI - real mean IBI| (ms): grows over the hours if the level drifts;
  offset         the same with its sign (generated longer > 0);
  SD ratio       median of generated SD / real SD within the window (1 = real spread);
  RMSSD ratio    median of generated RMSSD / real RMSSD within the window (1 = real beat-to-beat variation; a
                 beat is a run of equal valid samples, no difference across a gap);
  jump gen/real  mean |change of the window mean| between neighbouring windows 30 s apart (ms).
Then the same by sleep stage. Reads only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EPOCH = 750
STAGES = {0: "W", 1: "N1", 2: "N2", 3: "Deep", 4: "REM"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--real", required=True)
    parser.add_argument("--generated", nargs="+", required=True, help="name=folder pattern with {fold}")
    parser.add_argument("--hours", type=int, default=9, help="hours shown; later windows go into the last row")
    parser.add_argument("--min-samples", type=int, default=125)
    parser.add_argument("--only-folds", type=int, nargs="+", default=None)
    return parser.parse_args(argv)


def window_stats(ibi, min_samples):
    valid = ibi > 0
    count = valid.sum(axis=1)
    mean = np.where(valid, ibi, 0).sum(axis=1) / np.maximum(count, 1)
    sd = np.sqrt(np.where(valid, (ibi - mean[:, None]) ** 2, 0).sum(axis=1) / np.maximum(count, 1))
    ok = count >= min_samples
    return np.where(ok, mean, np.nan), np.where(ok, sd, np.nan)


def window_rmssd(ibi, ok):
    """RMSSD (s) of each window [n, 750] where ok; nan elsewhere or with fewer than two consecutive beats."""
    out = np.full(len(ibi), np.nan)
    for k in np.flatnonzero(ok):
        w = ibi[k]
        beats = w[np.concatenate([[0], np.flatnonzero(np.diff(w)) + 1])]
        d = np.diff(beats)[(beats[:-1] > 0) & (beats[1:] > 0)]
        if d.size:
            out[k] = np.sqrt(np.mean(d ** 2))
    return out


def night_rows(gen_path, real_path, min_samples, hours):
    with np.load(gen_path, allow_pickle=True) as z:
        gen, stages, index = z["data"].reshape(-1), z["stages"], z["epoch_index"] if "epoch_index" in z.files else None
    with np.load(real_path, allow_pickle=True) as z:
        real = z["data"].reshape(-1)
    n = min(gen.size, real.size) // EPOCH
    g_windows, r_windows = gen[: n * EPOCH].reshape(n, EPOCH), real[: n * EPOCH].reshape(n, EPOCH)
    g_mean, g_sd = window_stats(g_windows, min_samples)
    r_mean, r_sd = window_stats(r_windows, min_samples)
    both = np.isfinite(g_mean) & np.isfinite(r_mean)
    rmssd_ratio = window_rmssd(g_windows, both) / window_rmssd(r_windows, both)
    index = np.arange(n) if index is None else np.asarray(index[:n])
    hour = np.minimum((index - index[0]) * 30 // 3600, hours - 1).astype(int)
    stage = np.asarray(stages[::EPOCH][:n]).astype(int)
    next_ok = np.append(np.diff(index) == 1, False)                    # window k and k+1 are 30 s apart
    jump_g = np.append(np.abs(np.diff(g_mean)), np.nan)
    jump_r = np.append(np.abs(np.diff(r_mean)), np.nan)
    return dict(hour=hour, stage=stage, offset=(g_mean - r_mean) * 1000, ratio=g_sd / r_sd, rmssd_ratio=rmssd_ratio,
                jump_g=np.where(next_ok, jump_g, np.nan) * 1000, jump_r=np.where(next_ok, jump_r, np.nan) * 1000)


def table(rows, key, groups, labels):
    out = []
    for g, label in zip(groups, labels):
        pick = rows[key] == g
        off = rows["offset"][pick]
        ratio = rows["ratio"][pick]
        rmssd = rows["rmssd_ratio"][pick]
        rmssd = rmssd[np.isfinite(rmssd)]
        jg, jr = rows["jump_g"][pick], rows["jump_r"][pick]
        windows = int(np.isfinite(off).sum())
        if windows == 0:
            continue
        out.append(dict(group=label, windows=windows, abs_offset_ms=float(np.nanmean(np.abs(off))),
                        offset_ms=float(np.nanmean(off)), sd_ratio=float(np.nanmedian(ratio)),
                        rmssd_ratio=float(np.median(rmssd)) if rmssd.size else float("nan"),
                        jump_gen_ms=float(np.nanmean(jg)) if np.isfinite(jg).any() else float("nan"),
                        jump_real_ms=float(np.nanmean(jr)) if np.isfinite(jr).any() else float("nan")))
    return out


def show(title, rows):
    print(title)
    print(f"{'':10s}{'windows':>9s}{'|offset| ms':>13s}{'offset ms':>11s}{'SD ratio':>10s}{'RMSSD ratio':>13s}"
          f"{'jump gen':>10s}{'jump real':>11s}")
    for r in rows:
        print(f"{r['group']:10s}{r['windows']:>9d}{r['abs_offset_ms']:>13.0f}{r['offset_ms']:>+11.0f}{r['sd_ratio']:>10.2f}"
              f"{r['rmssd_ratio']:>13.2f}{r['jump_gen_ms']:>10.0f}{r['jump_real_ms']:>11.0f}")


def main(argv=None):
    args = parse_args(argv)
    folds = json.loads(args.folds.read_text(encoding="utf-8"))["folds"]
    if args.only_folds is not None:
        folds = [f for f in folds if f["fold"] in args.only_folds]
    real_dir = Path(args.real).expanduser()
    generators = []
    for spec in args.generated:
        name, sep, pattern = spec.partition("=")
        if not sep or not name or "{fold}" not in pattern:
            raise SystemExit(f"--generated {spec!r}: give name=folder pattern with {{fold}}")
        generators.append((name, pattern))
    result = {}
    for name, pattern in generators:
        parts = []
        for fold in folds:
            folder = Path(pattern.format(fold=fold["fold"])).expanduser()
            nights = sorted(folder.glob("*.npz"))
            if not nights:
                raise SystemExit(f"{name}: no nights in {folder}")
            parts += [night_rows(p, real_dir / p.name, args.min_samples, args.hours) for p in nights]
        rows = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        hours = table(rows, "hour", range(args.hours),
                      [f"hour {h}" + ("+" if h == args.hours - 1 else "") for h in range(args.hours)])
        stages = table(rows, "stage", list(STAGES), list(STAGES.values()))
        whole = table(dict(rows, all=np.zeros(rows["hour"].size, int)), "all", [0], ["all"])
        result[name] = dict(nights=len(parts), hours=hours, stages=stages, all=whole)
        show(f"\n== {name}: {len(parts)} nights, by hour since the start of the night", hours + whole)
        show(f"-- {name}: by stage", stages)
    return result


if __name__ == "__main__":
    main()
