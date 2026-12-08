r"""Generated IBI nights with each 30-s window's level and spread set to the real window's (new folders only).

  python experiments/calibrate_generated.py --folds FOLDS/folds.json --real REAL \
      --generated ".../ppg50ctx_fold{fold}_self_e20/ibi_elgendi_local_fix/night_npz" \
      --output-dir ".../ppg50ctx_fold{fold}_self_e20/ibi_elgendi_local_fix/night_npz_cal" [--match mean sd]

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
    parser.add_argument("--only-folds", type=int, nargs="+", default=None)
    return parser.parse_args(argv)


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
    options = dict(match=args.match, min_samples=args.min_samples, max_scale=args.max_scale, real=str(real_dir))
    for fold, source, target in plans:
        target.mkdir(parents=True)
        report = {}
        for path in sorted(source.glob("*.npz")):
            with np.load(path, allow_pickle=True) as z:
                gen_night = {k: z[k] for k in z.files}
            with np.load(real_dir / path.name, allow_pickle=True) as z:
                real_data, real_stages = z["data"], z["stages"]
            if gen_night["data"].shape != real_data.shape or not np.array_equal(gen_night["stages"], real_stages):
                raise SystemExit(f"{path.name}: the generated and the real night differ in length or stages")
            n = gen_night["data"].size // EPOCH
            gen = gen_night["data"].reshape(-1)[: n * EPOCH].reshape(n, EPOCH).astype(np.float64)
            real = real_data.reshape(-1)[: n * EPOCH].reshape(n, EPOCH).astype(np.float64)
            out, rows, shift, scale = calibrate(gen, real, args.match, args.min_samples, args.max_scale)
            data = gen_night["data"].reshape(-1).astype(np.float32).copy()
            data[: n * EPOCH] = out.reshape(-1)
            gen_night["data"] = data.reshape(gen_night["data"].shape)
            gen_night["calibration"] = np.array(json.dumps(options))
            np.savez_compressed(target / path.name, **gen_night)
            report[path.stem] = dict(windows=int(n), changed=int(rows.sum()),
                                     mean_abs_shift_ms=float(np.abs(shift).mean() * 1000) if shift.size else None,
                                     median_scale=float(np.median(scale)) if scale.size else None)
        (target / "calibration.json").write_text(json.dumps(dict(options=options, nights=report), indent=1),
                                                 encoding="utf-8")
        shifts = [v["mean_abs_shift_ms"] for v in report.values() if v["mean_abs_shift_ms"] is not None]
        scales = [v["median_scale"] for v in report.values() if v["median_scale"] is not None]
        changed = sum(v["changed"] for v in report.values()) / max(1, sum(v["windows"] for v in report.values()))
        print(f"fold {fold['fold']}: {len(report)} nights, {changed:.1%} of windows calibrated, mean |shift| "
              f"{np.mean(shifts) if shifts else float('nan'):.0f} ms, median scale "
              f"{np.median(scales) if scales else float('nan'):.2f} -> {target}")
    return dict(folds=[f["fold"] for f, _, _ in plans])


if __name__ == "__main__":
    main()
