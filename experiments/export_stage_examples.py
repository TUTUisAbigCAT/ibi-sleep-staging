r"""Typical 30-s IBI windows per sleep stage from the real nights, for a figure (reads only; one small CSV).

  python experiments/export_stage_examples.py --real REAL --output stage_examples.csv [--participant S0xx]

REAL is the folder of real night NPZ files (data: IBI in seconds at 25 Hz, 0 where invalid; stages per sample:
0 W, 1 N1, 2 N2, 3 N3, 4 REM). Stages shown: W, Light (N2 only, the typical light sleep), Deep (N3), REM.
A candidate epoch has at least --min-valid of its 750 samples valid (> 0; default 0.9) and lies in a stable
stretch: the --stable epochs before and after have the same stage (default 2), so it is not a transition. Every
run prints, per stage over all nights, how many epochs pass each condition and the stage codes found, so a strict
setting that leaves no participant shows where the epochs went. Invalid samples stay 0 in the CSV (a gap).

Prints, per stage over every participant with candidates in all four stages, the median over participants of:
  level   the epoch's mean IBI minus the participant's mean over their candidates of all four stages (ms);
  sd      the IBI standard deviation inside the epoch (ms, over its valid 25 Hz samples);
  rmssd   root mean square of successive beat differences inside the epoch (ms; a beat is a run of equal valid
          samples; differences across a gap are left out).
Then picks one participant (--participant, or the one whose smallest candidate count over the four stages is the
largest) and, per stage, that participant's candidate closest to their median mean IBI and SD for the stage
(both scaled by their spread over those candidates): a typical epoch, not an extreme one. All four examples come
from the same night, so their levels can be compared.
--output (never overwritten): sid, stage, epoch, t_s, ibi_ms, one row where the IBI changes (the signal is a step
per beat) and one at 30 s, so the CSV redraws the 25 Hz signal exactly and is small enough to paste.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics

import numpy as np

EPOCH = 750
FS = 25
STAGES = (("W", 0), ("Light", 2), ("Deep", 3), ("REM", 4))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real", type=Path, required=True, help="folder of the real night NPZ files")
    parser.add_argument("--output", type=Path, required=True, help="CSV to write; must not exist")
    parser.add_argument("--participant", default=None, help="default: the one with the most candidates in its rarest stage")
    parser.add_argument("--stable", type=int, default=2, help="epochs on each side that must share the stage")
    parser.add_argument("--min-valid", type=float, default=0.9, help="share of valid samples an epoch needs")
    return parser.parse_args(argv)


def beats(window):
    """Values of the runs of equal samples (one per beat, 0 for a gap) of a 750-sample window."""
    change = np.flatnonzero(np.diff(window)) + 1
    return window[np.concatenate([[0], change])]


def candidates(data, stages, stable, min_valid, counts=None):
    """{stage code: [(epoch, window in s)]} for epochs with enough valid samples inside a stable stretch;
    counts (if given) gets, per stage code, epochs / in a stable stretch / also valid enough / fully valid."""
    n = len(data) // EPOCH
    windows = data[:n * EPOCH].reshape(n, EPOCH)
    labels = stages[:n * EPOCH:EPOCH]
    out = {code: [] for _, code in STAGES}
    for k in range(n):
        code = int(labels[k])
        stable_here = stable <= k < n - stable and np.all(labels[k - stable:k + stable + 1] == code)
        share = float(np.mean(windows[k] > 0))
        if counts is not None:
            c = counts.setdefault(code, [0, 0, 0, 0])
            c[0] += 1
            c[1] += bool(stable_here)
            c[2] += bool(stable_here and share >= min_valid)
            c[3] += bool(stable_here and share == 1.0)
        if code in out and stable_here and share >= min_valid:
            out[code].append((k, windows[k].astype(np.float64)))
    return out


def features(window):
    valid = window[window > 0]
    b = beats(window) * 1000
    d = np.diff(b)[(b[:-1] > 0) & (b[1:] > 0)]
    return dict(mean=float(valid.mean() * 1000), sd=float(valid.std() * 1000),
                rmssd=float(np.sqrt(np.mean(d ** 2))) if len(d) else 0.0)


def typical(cands):
    """The candidate closest to the median mean IBI and SD (each scaled by its spread)."""
    feats = [features(w) for _, w in cands]
    def spread(values):
        s = statistics.pstdev(values) if len(values) > 1 else 0.0
        return s if s > 0 else 1.0
    means, sds = [f["mean"] for f in feats], [f["sd"] for f in feats]
    m, s, sm, ss = statistics.median(means), statistics.median(sds), spread(means), spread(sds)
    best = min(range(len(cands)), key=lambda i: ((means[i] - m) / sm) ** 2 + ((sds[i] - s) / ss) ** 2)
    return cands[best], feats[best]


def step_rows(sid, stage, epoch, window):
    rows, previous = [], None
    for i, v in enumerate(window):
        if v != previous:
            rows.append([sid, stage, epoch, f"{i / FS:.2f}", f"{v * 1000:.1f}"])
            previous = v
    rows.append([sid, stage, epoch, f"{EPOCH / FS:.2f}", f"{window[-1] * 1000:.1f}"])
    return rows


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"never overwritten: {args.output}")
    files = sorted(args.real.glob("*.npz"))
    if not files:
        raise SystemExit(f"no NPZ files in {args.real}")
    per, counts, nights = {}, {}, 0
    for path in files:
        if "__copy" in path.stem:
            continue
        nights += 1
        with np.load(path) as z:
            cands = candidates(z["data"].reshape(-1), z["stages"].reshape(-1), args.stable, args.min_valid, counts)
        if all(cands[code] for _, code in STAGES):
            per[path.stem] = cands
    print(f"== epochs over {nights} nights (stable: {args.stable} epochs each side; valid: >= {args.min_valid:.0%} of samples)")
    print("code   epochs   stable   +valid   +fully_valid")
    for code in sorted(counts):
        name = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}.get(code, "?")
        print(f"{code:>2} {name:<4}" + "".join(f"{v:9d}" for v in counts[code]))
    if not per:
        raise SystemExit("no participant has candidates in all four stages: try --stable 1 or a lower --min-valid")

    rows = {name: dict(level=[], sd=[], rmssd=[]) for name, _ in STAGES}
    for sid, cands in per.items():
        feats = {name: [features(w) for _, w in cands[code]] for name, code in STAGES}
        person = statistics.mean(f["mean"] for fs in feats.values() for f in fs)
        for name, _ in STAGES:
            rows[name]["level"].append(statistics.median(f["mean"] for f in feats[name]) - person)
            rows[name]["sd"].append(statistics.median(f["sd"] for f in feats[name]))
            rows[name]["rmssd"].append(statistics.median(f["rmssd"] for f in feats[name]))
    print(f"== all participants with candidates in every stage: {len(per)} of {nights} nights")
    print("stage    level_ms    sd_ms   rmssd_ms   (median over participants)")
    for name, _ in STAGES:
        r = rows[name]
        print(f"{name:<6} {statistics.median(r['level']):+9.1f} {statistics.median(r['sd']):8.1f} "
              f"{statistics.median(r['rmssd']):9.1f}")

    ranking = sorted(per, key=lambda s: (-min(len(per[s][c]) for _, c in STAGES), s))
    sid = args.participant or ranking[0]
    if sid not in per:
        raise SystemExit(f"{sid} has no candidates in every stage")
    print("== participants with the most candidates in their rarest stage: "
          + ", ".join(f"{s} ({min(len(per[s][c]) for _, c in STAGES)})" for s in ranking[:5]))
    print(f"== {sid}: the typical epoch per stage")
    print("stage   epoch  candidates  mean_ms   sd_ms  rmssd_ms  beats  valid")
    out = []
    for name, code in STAGES:
        (epoch, window), f = typical(per[sid][code])
        print(f"{name:<6} {epoch:6d} {len(per[sid][code]):10d} {f['mean']:8.1f} {f['sd']:7.1f} {f['rmssd']:9.1f} "
              f"{int(np.sum(beats(window) > 0)):6d} {np.mean(window > 0):6.0%}")
        out.extend(step_rows(sid, name, epoch, window))
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sid", "stage", "epoch", "t_s", "ibi_ms"])
        writer.writerows(out)
    print(f"wrote {args.output} ({len(out)} rows)")
    return dict(participant=sid, participants=len(per), rows=len(out))


if __name__ == "__main__":
    main()
