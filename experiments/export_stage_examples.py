r"""Typical 30-s IBI windows per sleep stage from the real nights, for a figure (reads only; one small CSV).

  python experiments/export_stage_examples.py --real REAL --output stage_examples.csv [--participant S0xx]

REAL is the folder of real night NPZ files (data: IBI in seconds at 25 Hz, 0 where invalid; stages per sample:
0 W, 1 N1, 2 N2, 3 N3, 4 REM). Stages shown: W, Light (N2 only, the typical light sleep), Deep (N3), REM.
A candidate epoch is fully valid (all 750 samples > 0) and lies in a stable stretch: the two epochs before and the
two after have the same stage, so it is not a transition.

Prints, per stage over every participant with candidates in all four stages, the median over participants of:
  level   the epoch's mean IBI minus the participant's mean over their candidates of all four stages (ms);
  sd      the IBI standard deviation inside the epoch (ms, over the 25 Hz samples);
  rmssd   root mean square of successive beat differences inside the epoch (ms; a beat is a run of equal samples).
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
    return parser.parse_args(argv)


def beats(window):
    """Values of the runs of equal samples (one per beat) of a 750-sample window."""
    change = np.flatnonzero(np.diff(window)) + 1
    return window[np.concatenate([[0], change])]


def candidates(data, stages, stable):
    """{stage code: [(epoch, window in s)]} for fully valid epochs inside a stable stretch."""
    n = len(data) // EPOCH
    windows = data[:n * EPOCH].reshape(n, EPOCH)
    labels = stages[:n * EPOCH:EPOCH]
    out = {code: [] for _, code in STAGES}
    for k in range(stable, n - stable):
        code = int(labels[k])
        if code in out and np.all(labels[k - stable:k + stable + 1] == code) and np.all(windows[k] > 0):
            out[code].append((k, windows[k].astype(np.float64)))
    return out


def features(window):
    b = beats(window) * 1000
    return dict(mean=float(window.mean() * 1000), sd=float(window.std() * 1000),
                rmssd=float(np.sqrt(np.mean(np.diff(b) ** 2))) if len(b) > 1 else 0.0)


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
    per = {}
    for path in files:
        if "__copy" in path.stem:
            continue
        with np.load(path) as z:
            cands = candidates(z["data"].reshape(-1), z["stages"].reshape(-1), args.stable)
        if all(cands[code] for _, code in STAGES):
            per[path.stem] = cands
    if not per:
        raise SystemExit("no participant has stable, fully valid epochs in all four stages")

    rows = {name: dict(level=[], sd=[], rmssd=[]) for name, _ in STAGES}
    for sid, cands in per.items():
        feats = {name: [features(w) for _, w in cands[code]] for name, code in STAGES}
        person = statistics.mean(f["mean"] for fs in feats.values() for f in fs)
        for name, _ in STAGES:
            rows[name]["level"].append(statistics.median(f["mean"] for f in feats[name]) - person)
            rows[name]["sd"].append(statistics.median(f["sd"] for f in feats[name]))
            rows[name]["rmssd"].append(statistics.median(f["rmssd"] for f in feats[name]))
    print(f"== all participants with candidates in every stage: {len(per)} of {len(files)} nights")
    print("stage    level_ms    sd_ms   rmssd_ms   (median over participants)")
    for name, _ in STAGES:
        r = rows[name]
        print(f"{name:<6} {statistics.median(r['level']):+9.1f} {statistics.median(r['sd']):8.1f} "
              f"{statistics.median(r['rmssd']):9.1f}")

    ranking = sorted(per, key=lambda s: (-min(len(per[s][c]) for _, c in STAGES), s))
    sid = args.participant or ranking[0]
    if sid not in per:
        raise SystemExit(f"{sid} has no stable, fully valid epochs in every stage")
    print("== participants with the most candidates in their rarest stage: "
          + ", ".join(f"{s} ({min(len(per[s][c]) for _, c in STAGES)})" for s in ranking[:5]))
    print(f"== {sid}: the typical epoch per stage")
    print("stage   epoch  candidates  mean_ms   sd_ms  rmssd_ms  beats")
    out = []
    for name, code in STAGES:
        (epoch, window), f = typical(per[sid][code])
        print(f"{name:<6} {epoch:6d} {len(per[sid][code]):10d} {f['mean']:8.1f} {f['sd']:7.1f} {f['rmssd']:9.1f} "
              f"{len(beats(window)):6d}")
        out.extend(step_rows(sid, name, epoch, window))
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sid", "stage", "epoch", "t_s", "ibi_ms"])
        writer.writerows(out)
    print(f"wrote {args.output} ({len(out)} rows)")
    return dict(participant=sid, participants=len(per), rows=len(out))


if __name__ == "__main__":
    main()
