r"""Add the real heart's movement response to generated nights: a cheap test of ACC as a generator condition.

  python experiments/inject_movement_response.py --folds FOLDS/folds.json --real REAL --acc ACC \
      --generated ".../ppg50n1n2_fold{fold}_best/ibi_elgendi_local_fix/night_npz" \
      --output "OUT/fold{fold}" [--onset-mg 40] [--quiet-mg 10] [--quiet-s 30] [--length-s 30] [--taper-s 6]

movement_hr_response.py showed that in real nights the IBI shortens for ~20 s after a wrist movement (wrist PPG:
about -100 ms at 4-5 s, of which ECG confirms most) and that generated nights have none of it. Before training a
generator conditioned on ACC, this tests whether the classifier cares: per fold,
  template   the movement-locked IBI change of the real nights (mean over the fold's classifier training
             participants, each participant's mean over its onsets; movement_hr_response.py's onsets and
             baseline), from the onset to --length-s s, the last --taper-s s tapered to 0. Validation and test
             participants never enter it.
  injection  every night of the fold's generated folder gets template[lag] (ms) added to its valid IBI samples
             (IBI > 0) in the seconds after each movement onset found in that participant's ACC (the same onsets
             as the diagnostic, at the same seconds: the generated nights line up with the real ones by
             epoch_index).
OUT/fold<k>/<SID>.npz keep every key of the generated night, with data changed and movement_onsets_s (seconds
from the night's first epoch) and movement_template_ms added; OUT/fold<k>/injection.json has the template, the
onset counts and a check (the movement-locked curve of the generated nights before and after). Existing files
are kept, so a stopped run goes on. Reads the inputs only.
Then: make_replacement_sets.py --arms aug:gen:all --generated "OUT/fold{fold}" --suffix movresp.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np

import movement_hr_response as mhr

EPOCH, FS, SECONDS = 750, 25, 30


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--acc", type=Path, required=True)
    parser.add_argument("--generated", required=True, help="folder pattern of generated nights with {fold}")
    parser.add_argument("--output", required=True, help="new folder pattern with {fold}")
    parser.add_argument("--onset-mg", type=float, default=40.0)
    parser.add_argument("--quiet-mg", type=float, default=10.0)
    parser.add_argument("--quiet-s", type=int, default=30)
    parser.add_argument("--window-s", type=int, default=60, help="data needed on both sides of an onset")
    parser.add_argument("--length-s", type=int, default=30, help="template length after the onset")
    parser.add_argument("--taper-s", type=int, default=6)
    parser.add_argument("--only-folds", type=int, nargs="+", default=None)
    args = parser.parse_args(argv)
    for name in ("generated", "output"):
        if "{fold}" not in getattr(args, name):
            parser.error(f"--{name} needs {{fold}}")
    if not 0 <= args.taper_s <= args.length_s <= args.window_s:
        parser.error("need 0 <= --taper-s <= --length-s <= --window-s")
    args.seed = 0
    return args


def participant_curve(series, args):
    """Mean movement-locked IBI change (ms) of the real night, lags -window..+window; None without onsets."""
    onsets = mhr.find_onsets(series, args, np.random.default_rng(0))[0]
    if not onsets:
        return None, []
    curves, _ = mhr.locked(series["real"], onsets, args.window_s)
    if not np.isfinite(curves).any():
        return None, onsets
    with np.errstate(all="ignore"):
        return np.nanmean(curves, axis=0), onsets


def make_template(curves, args):
    """Mean over participants of lags 0..length-1, the last taper-s seconds ramped to 0 (ms)."""
    w = args.window_s
    with np.errstate(all="ignore"):
        mean = np.nanmean(np.array(curves), axis=0)[w:w + args.length_s]
    mean = np.nan_to_num(mean)
    if args.taper_s:
        mean[-args.taper_s:] *= np.linspace(1, 0, args.taper_s + 1)[1:]
    return mean


def inject(data, index, start, onsets, template):
    """data [n*750] (s) with template (ms) added after each onset second (grid seconds from epoch `start`)."""
    out = np.array(data, dtype=np.float32, copy=True).reshape(-1, SECONDS, FS)
    row = {int(e): k for k, e in enumerate(index)}
    for t in onsets:
        for lag, delta in enumerate(template):
            second = t + lag
            k = row.get(start + second // SECONDS)
            if k is None:
                continue
            samples = out[k, second % SECONDS]
            samples[samples > 0] += np.float32(delta / 1000.0)
    return out.reshape(np.shape(data))


def write_npz(path, arrays):
    temporary = path.with_name("." + path.stem + ".partial.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def main(argv=None):
    args = parse_args(argv)
    folds = json.loads(args.folds.read_text(encoding="utf-8"))["folds"]
    if args.only_folds is not None:
        folds = [f for f in folds if f["fold"] in args.only_folds]
    real_dir = args.real.expanduser()
    cache = {}                             # sid -> (series without generated, curve, onsets, first epoch)

    def real_part(sid):
        if sid not in cache:
            path = real_dir / f"{sid}.npz"
            series = mhr.participant_series(sid, path, None, args.acc)
            curve, onsets = participant_curve(series, args)
            with np.load(path, allow_pickle=True) as z:
                start = int(np.min(z["epoch_index"]))
            cache[sid] = (series, curve, onsets, start)
        return cache[sid]

    summary = {}
    for fold in folds:
        source = Path(args.generated.format(fold=fold["fold"])).expanduser()
        target = Path(args.output.format(fold=fold["fold"])).expanduser()
        if not source.is_dir():
            raise SystemExit(f"fold {fold['fold']}: no generated folder {source}")
        if target.resolve() == source.resolve():
            raise SystemExit("--output must be a new folder")
        target.mkdir(parents=True, exist_ok=True)
        curves = [c for c in (real_part(s)[1] for s in fold["train"]) if c is not None]
        if not curves:
            raise SystemExit(f"fold {fold['fold']}: no movement onset in the training participants")
        template = make_template(curves, args)
        before, after, counts = [], [], dict(nights=0, kept=0, onsets=0)
        for path in sorted(source.glob("*.npz")):
            sid = mhr.acc_inputs.subject_of(path.stem)
            series, _, onsets, start = real_part(sid)
            out_path = target / path.name
            counts["nights"] += 1
            counts["onsets"] += len(onsets)
            with np.load(path, allow_pickle=True) as z:
                arrays = {k: z[k] for k in z.files}
            g_index, _, g_seconds = mhr.night_seconds(path)
            length = series["activity"].size // SECONDS
            if onsets:
                b, _ = mhr.locked(mhr.on_grid(g_index, g_seconds, start, length), onsets, args.window_s)
                before.append(np.nanmean(b, axis=0) if np.isfinite(b).any() else None)
            if out_path.is_file():
                counts["kept"] += 1
                injected = out_path
            else:
                arrays["data"] = inject(arrays["data"], arrays["epoch_index"], start, onsets, template)
                arrays["movement_onsets_s"] = np.asarray(onsets, dtype=np.int64)
                arrays["movement_template_ms"] = template.astype(np.float32)
                write_npz(out_path, arrays)
                injected = out_path
            if onsets:
                i_index, _, i_seconds = mhr.night_seconds(injected)
                a, _ = mhr.locked(mhr.on_grid(i_index, i_seconds, start, length), onsets, args.window_s)
                after.append(np.nanmean(a, axis=0) if np.isfinite(a).any() else None)
        check = {name: mhr.summarize(v, args.window_s) for name, v in (("before", before), ("after", after))}
        report = dict(fold=fold["fold"], template_ms=np.round(template, 2).tolist(),
                      template_from_participants=len(curves), **counts,
                      check={k: None if v is None else dict(at=v["at"], peak_ms=v["peak_ms"], peak_lag_s=v["peak_lag_s"])
                             for k, v in check.items()},
                      settings=dict(onset_mg=args.onset_mg, quiet_mg=args.quiet_mg, quiet_s=args.quiet_s,
                                    window_s=args.window_s, length_s=args.length_s, taper_s=args.taper_s,
                                    generated=str(source)))
        (target / "injection.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        summary[fold["fold"]] = report
        b, a = check["before"], check["after"]
        print(f"fold {fold['fold']}: {counts['nights']} nights ({counts['kept']} kept), {counts['onsets']} onsets; "
              f"template from {len(curves)} training participants, min {template.min():.1f} ms at "
              f"{int(template.argmin())} s; generated peak 0-20 s before {b['peak_ms'] if b else float('nan'):.1f} "
              f"-> after {a['peak_ms'] if a else float('nan'):.1f} ms", flush=True)
    return summary


if __name__ == "__main__":
    main()
