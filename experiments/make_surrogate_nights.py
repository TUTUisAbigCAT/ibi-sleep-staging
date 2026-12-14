r"""Non-generative stand-ins for calibrated generated nights: do we need the generator at all?

  python experiments/make_surrogate_nights.py --folds FOLDS/folds.json --real REAL --mode shuffle|swap \
      --output-dir "OUT/fold{fold}" [--seed 0] [--min-samples 125] [--max-scale 3]

A calibrated generated night (calibrate_generated.py) keeps every 30-s window's mean IBI and SD from the real
night and takes the beat-to-beat detail from the generator. Two controls with the same window means and SDs and
no generator, for the fold's classifier training participants (the only ones whose copies an aug arm uses):
  shuffle  each window's own beats in a random order: inside every run of valid samples the inner beat intervals
           (runs of one IBI value in the 25 Hz step signal) are permuted, the first and last, cut by the window
           or by a gap, stay where they are, invalid samples (0) stay 0. The samples are the same, so the mean and
           SD are exactly the real window's; only the order of the beats is lost.
  swap     each window replaced by a real window of the same stage (the stored code) from another training
           participant of the fold, picked at random, then shifted and scaled to the window's mean and SD as
           calibrate_generated.py does (only valid samples, scale clipped to 1/--max-scale .. --max-scale, IBI
           kept >= 0.2 s). The detail is real but someone else's, where a calibrated night has the generator's.
           Windows without --min-samples valid samples, or whose stage has no donor, stay real.
Validation and test participants are never copied and never donors. Every key of the real night is kept
(stages, epoch_index, fs, ahi, ...), data changed, plus surrogate (the options as JSON). OUT/fold<k>/surrogate.json
gives the windows changed per night. Output folders are never overwritten.
Then: make_replacement_sets.py --arms aug:gen:all --generated "OUT/fold{fold}" --suffix shuffle (or swap).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np

from calibrate_generated import calibrate, window_stats

EPOCH = 750


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True, help="folder of the real nights")
    parser.add_argument("--mode", choices=["shuffle", "swap"], required=True)
    parser.add_argument("--output-dir", required=True, help="a fold's output folder, with {fold}; must not exist")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-samples", type=int, default=125, help="valid samples a window needs (of 750)")
    parser.add_argument("--max-scale", type=float, default=3.0)
    parser.add_argument("--only-folds", type=int, nargs="+", default=None)
    args = parser.parse_args(argv)
    if "{fold}" not in args.output_dir:
        parser.error("--output-dir needs {fold}")
    if args.max_scale < 1:
        parser.error("--max-scale must be 1 or more")
    return args


def runs(values):
    """[(start, end)] of the runs of equal consecutive values in a 1-d array."""
    if not values.size:
        return []
    edges = np.flatnonzero(np.diff(values) != 0) + 1
    starts = np.concatenate([[0], edges])
    ends = np.concatenate([edges, [values.size]])
    return list(zip(starts.tolist(), ends.tolist()))


def shuffle_window(window, rng):
    """The window with the inner beats of each valid stretch in a random order (same samples)."""
    out = window.copy()
    valid = window > 0
    for start, end in runs(valid.astype(np.int8)):
        if not valid[start]:
            continue
        beats = [(start + a, start + b) for a, b in runs(window[start:end])]
        if len(beats) < 4:                              # nothing to permute between the two cut edge beats
            continue
        inner = beats[1:-1]
        order = rng.permutation(len(inner))
        position = inner[0][0]
        for k in order:
            a, b = inner[k]
            out[position:position + (b - a)] = window[a]
            position += b - a
    return out


def participant_rng(seed, fold, sid):
    return np.random.default_rng([seed, int(fold), zlib.crc32(sid.encode())])


def load_windows(path):
    with np.load(path, allow_pickle=True) as z:
        night = {k: z[k] for k in z.files}
    n = night["data"].size // EPOCH
    windows = night["data"].reshape(-1)[: n * EPOCH].reshape(n, EPOCH).astype(np.float64)
    stages = np.asarray(night["stages"]).reshape(-1)[: n * EPOCH][::EPOCH].astype(np.int64)
    return night, windows, stages


def with_windows(night, windows, options):
    data = night["data"].reshape(-1).astype(np.float32).copy()
    data[: windows.size] = windows.reshape(-1)
    return dict(night, data=data.reshape(night["data"].shape), surrogate=np.array(json.dumps(options)))


def main(argv=None):
    args = parse_args(argv)
    folds = json.loads(args.folds.read_text(encoding="utf-8"))["folds"]
    if args.only_folds is not None:
        folds = [f for f in folds if f["fold"] in args.only_folds]
    real_dir = args.real.expanduser()
    plans = []
    for fold in folds:
        target = Path(args.output_dir.format(fold=fold["fold"])).expanduser()
        if target.exists():
            raise SystemExit(f"never overwritten: {target}")
        missing = [s for s in fold["train"] if not (real_dir / f"{s}.npz").is_file()]
        if missing:
            raise SystemExit(f"fold {fold['fold']}: no real night for {missing[:3]}")
        plans.append((fold, target))
    options = dict(mode=args.mode, seed=args.seed, min_samples=args.min_samples, max_scale=args.max_scale,
                   real=str(real_dir))
    summary = {}
    for fold, target in plans:
        train = sorted(fold["train"])
        nights = {sid: load_windows(real_dir / f"{sid}.npz") for sid in train}
        pool = {}                                       # stage -> (donor participant index, donor row)
        if args.mode == "swap":                         # donors: windows with enough valid samples
            found = {}
            for i, sid in enumerate(train):
                _, windows, stages = nights[sid]
                ok = window_stats(windows, args.min_samples)[2]
                for row in np.flatnonzero(ok):
                    found.setdefault(int(stages[row]), ([], []))
                    found[int(stages[row])][0].append(i)
                    found[int(stages[row])][1].append(int(row))
            pool = {stage: (np.array(a), np.array(b)) for stage, (a, b) in found.items()}
        target.mkdir(parents=True)
        report = {}
        for i, sid in enumerate(train):
            night, windows, stages = nights[sid]
            rng = participant_rng(args.seed, fold["fold"], sid)
            if args.mode == "shuffle":
                out = np.stack([shuffle_window(w, rng) for w in windows]) if len(windows) else windows
                changed = int((out != windows).any(axis=1).sum())
                donors_from = []
            else:
                donor = windows.copy()
                picked = np.zeros(len(windows), bool)
                donors_from = []
                for stage in np.unique(stages):
                    if int(stage) not in pool:
                        continue
                    who, where = pool[int(stage)]
                    candidates = np.flatnonzero(who != i)           # never the participant itself
                    if not candidates.size:
                        continue
                    rows_here = np.flatnonzero(stages == stage)
                    chosen = candidates[rng.integers(candidates.size, size=rows_here.size)]
                    for row, k in zip(rows_here, chosen):
                        donor[row] = nights[train[who[k]]][1][where[k]]
                    picked[rows_here] = True
                    donors_from.extend(train[j] for j in who[chosen])
                calibrated, rows, _, _ = calibrate(donor, windows, ["mean", "sd"], args.min_samples, args.max_scale)
                use = picked & rows                    # a donor, and the window has enough valid samples
                out = np.where(use[:, None], calibrated, windows)
                changed = int(use.sum())
            np.savez_compressed(target / f"{sid}.npz", **with_windows(night, out, options))
            report[sid] = dict(windows=int(len(windows)), changed=changed,
                               donors=len(set(donors_from)) if donors_from else None)
        (target / "surrogate.json").write_text(json.dumps(dict(options=options, fold=fold["fold"], nights=report),
                                                          indent=1), encoding="utf-8")
        total = sum(r["windows"] for r in report.values())
        share = sum(r["changed"] for r in report.values()) / max(1, total)
        print(f"fold {fold['fold']}: {len(report)} training nights, {share:.1%} of {total} windows "
              f"{'shuffled' if args.mode == 'shuffle' else 'swapped'} -> {target}", flush=True)
        summary[fold["fold"]] = dict(nights=len(report), windows=total, changed_share=share)
    return summary


if __name__ == "__main__":
    main()
