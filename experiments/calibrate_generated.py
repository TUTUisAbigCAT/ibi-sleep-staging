r"""Generated IBI nights with each 30-s window's level and spread set to the real window's (new folders only).

  python experiments/calibrate_generated.py --folds FOLDS/folds.json --real REAL \
      --generated ".../ppg50ctx_fold{fold}_self_e20/ibi_elgendi_local_fix/night_npz" \
      --output-dir ".../ppg50ctx_fold{fold}_self_e20/ibi_elgendi_local_fix/night_npz_cal" [--match mean sd] \
      [--smooth 1 | K | night | model]

A test of how much the classifier would gain if the generator got every window's mean IBI and beat-to-beat
spread right (what conditioning the generator on them could give at best), without training a generator.
For every generated night in the fold's --generated folder and every window where both the generated and the
real night have at least --min-samples valid samples (IBI > 0):
  mean  the generated window is shifted so that its mean IBI equals the real window's;
  sd    its deviations from its mean are scaled so that its SD equals the real window's (factor clipped to
        1/--max-scale ... --max-scale).
Only valid samples change (invalid ones stay 0); the result is kept at 0.2 s or more. Windows without enough
valid samples on either side are left as generated. Everything else in the file (stages, epoch_index, fs, ...)
is copied, plus calibration (the options). The folder written per fold must not exist yet;
calibration.json there gives per night the windows changed, the mean shift and the median scale.
Then build an arm from it: make_replacement_sets.py --generated <the output pattern> --arms aug:gen:all --suffix ...

--smooth asks how fine the real information has to be. 1 (default) is the above: every window takes the real
window's mean and SD. K (odd number of windows, e.g. 21 = +-5 min) or night corrects only the generator's slow
error: per window, the mean of (real - generated) window means and the mean real SD over the mean generated SD,
over the windows within (K - 1) / 2 epochs (by epoch_index) or over the whole night, both counted on the windows
valid in both nights. The generated window keeps its own deviation from that trend, so the generator's
window-to-window (stage) changes stay and only its baseline and drift are set from the real night: what a
generator given the night's slow heart-rate course as a condition would have to produce. A window is changed when
it is valid in the generated night and its neighbourhood has a window valid in both.

--smooth model sets every window to the real night's level without its short-term part: the real window means
(and SDs) are split as in window_level_diagnosis.py into slow (cosine terms down to 2 h), stage, medium (21-window
mean of the remainder) and rest, and the generated window takes slow + stage + medium, not rest. The generator's
own window-to-window jumps are gone, and so are the real night's short events (arousals, movements, noise): what a
two-level generator with a smooth, stage-consistent level would give. Windows without enough valid samples in
either night stay as generated.

Stretched nights (generate_stretched_nights.py: some epochs repeated or dropped, so the night is longer or shorter
than the real one) are matched by epoch_index: every generated window, a repeat too, takes the real window of its
source epoch, whose stage must be the same (--smooth 1 only). Hypnogram-transfer nights (with a donor) are refused:
this participant has no real windows for the donor's epochs. Every night is checked before anything is written;
calibration.json marks the stretched ones and counts their repeated windows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EPOCH = 750


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--real", required=True, help="folder of the real nights (REAL of make_replacement_sets)")
    parser.add_argument("--generated", required=True, help="a fold's generated night folder, with {fold}")
    parser.add_argument("--output-dir", required=True, help="a fold's output folder, with {fold}; must not exist")
    parser.add_argument("--match", nargs="+", choices=["mean", "sd"], default=["mean", "sd"])
    parser.add_argument("--min-samples", type=int, default=125, help="valid samples a window needs (of 750)")
    parser.add_argument("--max-scale", type=float, default=3.0)
    parser.add_argument("--smooth", default="1", help="1 (each window), K windows (odd), night or model")
    parser.add_argument("--only-folds", type=int, nargs="+", default=None)
    args = parser.parse_args(argv)
    if args.smooth in ("night", "model"):
        args.half = None
    else:
        try:
            k = int(args.smooth)
        except ValueError:
            parser.error("--smooth must be 1, an odd number of windows, night or model")
        if k < 1 or k % 2 == 0:
            parser.error("--smooth must be 1, an odd number of windows, night or model")
        args.half = (k - 1) // 2
    return args


def epoch_codes(stages, epochs):
    return np.asarray(stages).reshape(-1)[: epochs * EPOCH][::EPOCH]


def real_rows(path, real_dir):
    """None when the generated night has the real night's epochs (same stages); for a stretched night, the real
    row of every generated row, matched by epoch_index. SystemExit for a night that cannot be calibrated."""
    with np.load(path, allow_pickle=True) as z:
        if "donor" in z.files:
            raise SystemExit(f"{path.name}: a hypnogram-transfer night (donor {z['donor']}): this participant has "
                             "no real windows for the donor's epochs")
        g_stages = np.asarray(z["stages"])
        g_index = np.asarray(z["epoch_index"], dtype=np.int64) if "epoch_index" in z.files else None
    with np.load(real_dir / path.name, allow_pickle=True) as z:
        r_stages = np.asarray(z["stages"])
        r_index = np.asarray(z["epoch_index"], dtype=np.int64) if "epoch_index" in z.files else None
    if np.array_equal(g_stages, r_stages):
        return None
    if g_index is None or r_index is None:
        raise SystemExit(f"{path.name}: the generated and the real night differ in length or stages")
    row_of = {int(e): k for k, e in enumerate(r_index[: r_stages.size // EPOCH])}
    g_epochs = min(g_index.size, g_stages.size // EPOCH)
    rows = np.array([row_of.get(int(e), -1) for e in g_index[:g_epochs]], dtype=np.int64)
    if (rows < 0).any():
        raise SystemExit(f"{path.name}: {int((rows < 0).sum())} generated epochs are not in the real night")
    if not np.array_equal(epoch_codes(g_stages, g_epochs), epoch_codes(r_stages, r_stages.size // EPOCH)[rows]):
        raise SystemExit(f"{path.name}: the generated epochs' stages differ from the real epochs' (by epoch_index)")
    return rows


def window_stats(ibi, min_samples):
    valid = ibi > 0
    count = valid.sum(axis=1)
    mean = np.where(valid, ibi, 0).sum(axis=1) / np.maximum(count, 1)
    sd = np.sqrt(np.where(valid, (ibi - mean[:, None]) ** 2, 0).sum(axis=1) / np.maximum(count, 1))
    return mean, sd, count >= min_samples


def calibrate(gen, real, match, min_samples, max_scale):
    """(calibrated IBI [n, 750], rows changed, shift per changed row (s), scale per changed row)."""
    g_mean, g_sd, g_ok = window_stats(gen, min_samples)
    r_mean, r_sd, r_ok = window_stats(real, min_samples)
    rows = g_ok & r_ok
    scale = np.ones(len(gen))
    if "sd" in match:
        scale = np.where(rows & (g_sd > 0), np.clip(r_sd / np.where(g_sd > 0, g_sd, 1.0), 1 / max_scale, max_scale), 1.0)
    target = np.where(rows, r_mean, g_mean) if "mean" in match else g_mean
    out = gen.copy()
    valid = (gen > 0) & rows[:, None]
    moved = (gen - g_mean[:, None]) * scale[:, None] + target[:, None]
    out[valid] = np.maximum(moved[valid], 0.2)
    return out, rows, (target - g_mean)[rows], scale[rows]


def neighbourhood_mean(values, ok, index, half):
    """Per window: the mean of values over the ok windows whose epoch_index is within half of its own (all the
    night's ok windows when half is None); nan where there is none."""
    if half is None:
        mean = values[ok].mean() if ok.any() else np.nan
        return np.full(len(values), mean)
    order = np.argsort(index, kind="stable")
    sorted_index = index[order]
    summed = np.concatenate([[0.0], np.cumsum(np.where(ok, values, 0.0)[order])])
    counted = np.concatenate([[0], np.cumsum(ok[order])])
    lo = np.searchsorted(sorted_index, sorted_index - half, "left")
    hi = np.searchsorted(sorted_index, sorted_index + half, "right")
    count = counted[hi] - counted[lo]
    out = np.full(len(values), np.nan)
    out[order] = np.where(count > 0, (summed[hi] - summed[lo]) / np.maximum(count, 1), np.nan)
    return out


def calibrate_trend(gen, real, index, match, min_samples, max_scale, half):
    """Like calibrate, but the shift and the scale are the generator's mean error over a neighbourhood."""
    g_mean, g_sd, g_ok = window_stats(gen, min_samples)
    r_mean, r_sd, r_ok = window_stats(real, min_samples)
    both = g_ok & r_ok
    shift = neighbourhood_mean(r_mean, both, index, half) - neighbourhood_mean(g_mean, both, index, half)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = neighbourhood_mean(r_sd, both, index, half) / neighbourhood_mean(g_sd, both, index, half)
    rows = g_ok & np.isfinite(shift)
    scale = np.ones(len(gen))
    if "sd" in match:
        scale = np.where(rows & np.isfinite(ratio) & (ratio > 0),
                         np.clip(np.nan_to_num(ratio, nan=1.0), 1 / max_scale, max_scale), 1.0)
    target = np.where(rows, g_mean + np.nan_to_num(shift), g_mean) if "mean" in match else g_mean
    out = gen.copy()
    valid = (gen > 0) & rows[:, None]
    moved = (gen - g_mean[:, None]) * scale[:, None] + target[:, None]
    out[valid] = np.maximum(moved[valid], 0.2)
    return out, rows, (target - g_mean)[rows], scale[rows]


def calibrate_model(gen, real, codes, index, match, min_samples, max_scale, half=10, period_epochs=240,
                    min_windows=5):
    """Each window to the real night's slow + stage + medium level and spread (window_level_diagnosis.split)."""
    from window_level_diagnosis import CLASSES, split

    g_mean, g_sd, g_ok = window_stats(gen, min_samples)
    r_mean, r_sd, r_ok = window_stats(real, min_samples)
    names = np.array([CLASSES.get(int(c), "") for c in codes])
    targets, ok = {}, None
    for key, values in (("mean", r_mean), ("sd", r_sd)):
        parts = split(np.where(r_ok, values, np.nan), names, index, half, period_epochs, min_windows)
        if parts is None:
            return gen.copy(), np.zeros(len(gen), bool), np.array([]), np.array([])
        targets[key] = values - parts["rest"]
        ok = parts["ok"]
    rows = g_ok & ok
    scale = np.ones(len(gen))
    if "sd" in match:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = targets["sd"] / g_sd
        scale = np.where(rows & (g_sd > 0) & np.isfinite(ratio), np.clip(np.nan_to_num(ratio, nan=1.0),
                                                                        1 / max_scale, max_scale), 1.0)
    target = np.where(rows, np.nan_to_num(targets["mean"]), g_mean) if "mean" in match else g_mean
    out = gen.copy()
    valid = (gen > 0) & rows[:, None]
    moved = (gen - g_mean[:, None]) * scale[:, None] + target[:, None]
    out[valid] = np.maximum(moved[valid], 0.2)
    return out, rows, (target - g_mean)[rows], scale[rows]


def main(argv=None):
    args = parse_args(argv)
    if args.max_scale < 1:
        raise SystemExit("--max-scale must be 1 or more")
    folds = json.loads(args.folds.read_text(encoding="utf-8"))["folds"]
    if args.only_folds is not None:
        folds = [f for f in folds if f["fold"] in args.only_folds]
    real_dir = Path(args.real).expanduser()
    plans = []
    for fold in folds:
        source = Path(args.generated.format(fold=fold["fold"])).expanduser()
        target = Path(args.output_dir.format(fold=fold["fold"])).expanduser()
        if target.exists():
            raise SystemExit(f"never overwritten: {target}")
        if not source.is_dir():
            raise SystemExit(f"no generated folder: {source}")
        plans.append((fold, source, target))
    rows_of = {}                                              # every night checked before anything is written
    for fold, source, target in plans:
        for path in sorted(source.glob("*.npz")):
            rows_of[path] = real_rows(path, real_dir)
    stretched = sorted({p.name for p, rows in rows_of.items() if rows is not None})
    if stretched and args.smooth != "1":
        raise SystemExit(f"stretched nights ({', '.join(stretched[:3])}{', ...' if len(stretched) > 3 else ''}): "
                         "only --smooth 1")
    options = dict(match=args.match, min_samples=args.min_samples, max_scale=args.max_scale, real=str(real_dir),
                   smooth=args.smooth)
    for fold, source, target in plans:
        target.mkdir(parents=True)
        report = {}
        for path in sorted(source.glob("*.npz")):
            with np.load(path, allow_pickle=True) as z:
                gen_night = {k: z[k] for k in z.files}
            with np.load(real_dir / path.name, allow_pickle=True) as z:
                real_data, real_stages = z["data"], z["stages"]
            source_rows = rows_of[path]
            n = gen_night["data"].size // EPOCH
            gen = gen_night["data"].reshape(-1)[: n * EPOCH].reshape(n, EPOCH).astype(np.float64)
            real_epochs = real_data.size // EPOCH
            real = real_data.reshape(-1)[: real_epochs * EPOCH].reshape(real_epochs, EPOCH).astype(np.float64)
            real = real[:n] if source_rows is None else real[source_rows[:n]]
            index = (np.asarray(gen_night["epoch_index"], dtype=np.int64)[:n] if "epoch_index" in gen_night
                     else np.arange(n))
            if args.smooth == "model":                        # the real level without its short-term part
                codes = np.asarray(real_stages).reshape(-1)[: n * EPOCH][::EPOCH]
                out, rows, shift, scale = calibrate_model(gen, real, codes, index, args.match, args.min_samples,
                                                          args.max_scale)
            elif args.half == 0:                               # each window: the real window's own values
                out, rows, shift, scale = calibrate(gen, real, args.match, args.min_samples, args.max_scale)
            else:
                out, rows, shift, scale = calibrate_trend(gen, real, index, args.match, args.min_samples,
                                                          args.max_scale, args.half)
            data = gen_night["data"].reshape(-1).astype(np.float32).copy()
            data[: n * EPOCH] = out.reshape(-1)
            gen_night["data"] = data.reshape(gen_night["data"].shape)
            gen_night["calibration"] = np.array(json.dumps(options))
            np.savez_compressed(target / path.name, **gen_night)
            report[path.stem] = dict(windows=int(n), changed=int(rows.sum()),
                                     mean_abs_shift_ms=float(np.abs(shift).mean() * 1000) if shift.size else None,
                                     median_scale=float(np.median(scale)) if scale.size else None)
            if source_rows is not None:
                report[path.stem].update(stretched=True,
                                         repeated_windows=int(n - np.unique(source_rows[:n]).size))
        (target / "calibration.json").write_text(json.dumps(dict(options=options, nights=report), indent=1),
                                                 encoding="utf-8")
        shifts = [v["mean_abs_shift_ms"] for v in report.values() if v["mean_abs_shift_ms"] is not None]
        scales = [v["median_scale"] for v in report.values() if v["median_scale"] is not None]
        changed = sum(v["changed"] for v in report.values()) / max(1, sum(v["windows"] for v in report.values()))
        longer = [v for v in report.values() if v.get("stretched")]
        note = (f" ({len(longer)} stretched, {sum(v['repeated_windows'] for v in longer)} repeated windows)"
                if longer else "")
        print(f"fold {fold['fold']}: {len(report)} nights{note}, {changed:.1%} of windows calibrated, mean |shift| "
              f"{np.mean(shifts) if shifts else float('nan'):.0f} ms, median scale "
              f"{np.median(scales) if scales else float('nan'):.2f} -> {target}")
    return dict(folds=[f["fold"] for f, _, _ in plans])


if __name__ == "__main__":
    main()
