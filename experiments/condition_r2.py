r"""How much do generator conditions explain real IBI windows? (real data only, no generator, CPU)

  python experiments/condition_r2.py --real REAL_NIGHTS --meta participant_info.csv \
      [--sets all|proposed] [--repeats 3] [--models ridge hgb] [--output-dir DIR]

For every scored 30-s epoch of every real night (stage W / Light / Deep / REM, at least --min-valid of its samples
valid and --min-beats whole beats) it computes three window features from the 25 Hz IBI step signal:
  mean IBI (ms), log SDNN and log RMSSD (beat-to-beat, within valid stretches; the cut beats at the window
  edges and next to gaps are left out),
each both as is ("raw": between-person and within-person variation) and minus the participant's night median
("within": only what changes inside a night, which is what per-window calibration does not fix).
It then predicts each target from sets of conditions, with cross-validation by participant (GroupKFold, 5 folds,
--repeats random participant splits), and reports the out-of-fold R^2:
  stage                         the four stage indicators
  current                       stage + AHI + BMI + age + sex (the generator's conditions without apnea events,
                                which the night files do not carry)
  current - X                   drop one current condition: how much it adds (importance)
  current + Y                   add one candidate: time since sleep onset (hours), arousal index, cardiac or
                                metabolic history (arrhythmia, CAD or diabetes), mean SaO2, personal baseline
                                (the night's median window mean IBI and median log SDNN)
  current + all candidates
--sets proposed runs instead the candidate replacements of the demographics (no AHI, BMI or age), next to stage,
current and current + baseline for reference:
  stage + baseline, stage + sex + baseline, stage + baseline + time, stage + sex + baseline + time,
  stage + sex + baseline(sleep) + time   (baseline from the sleep epochs only, without W)
(--sets all runs both lists.)
Models: ridge (linear, standardised) and hgb (gradient-boosted trees: nonlinear, interactions). Every number is
the mean over repeats, with the SD over repeats. Participants are the unit of the split, so a condition only
scores if it generalises to people not seen in training. Only aggregate numbers are printed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics

import numpy as np

EPOCH = 750                                              # 30 s at 25 Hz
STAGE_MAP = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3}               # W, Light (N1+N2), Deep (N3), REM
STAGES = ("W", "Light", "Deep", "REM")
CURRENT = ("stage", "AHI", "BMI", "age", "sex")
CANDIDATES = ("time", "arousal", "cardiac", "SaO2", "baseline")
TARGETS = ("mean_ibi_raw", "log_sdnn_raw", "log_rmssd_raw", "mean_ibi_within", "log_sdnn_within", "log_rmssd_within")
COLUMNS = dict(stage=("stage_W", "stage_Light", "stage_Deep", "stage_REM"), AHI=("AHI",), BMI=("BMI",),
               age=("age",), sex=("sex_F",), time=("hours_since_onset",), arousal=("arousal_index",),
               cardiac=("cardiac",), SaO2=("SaO2",), baseline=("night_mean_ibi", "night_log_sdnn"),
               baseline_sleep=("night_mean_ibi_sleep", "night_log_sdnn_sleep"))
PROPOSED = {"stage + baseline": ("stage", "baseline"), "stage + sex + baseline": ("stage", "sex", "baseline"),
            "stage + baseline + time": ("stage", "baseline", "time"),
            "stage + sex + baseline + time": ("stage", "sex", "baseline", "time"),
            "stage + sex + baseline(sleep) + time": ("stage", "sex", "baseline_sleep", "time")}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real", type=Path, required=True, help="folder of the real night NPZ files (<SID>.npz)")
    parser.add_argument("--meta", type=Path, required=True, help="DREAMT participant_info.csv")
    parser.add_argument("--min-valid", type=float, default=0.5, help="share of valid samples an epoch needs")
    parser.add_argument("--min-beats", type=int, default=10)
    parser.add_argument("--sets", choices=("all", "proposed"), default="all")
    parser.add_argument("--repeats", type=int, default=3, help="random participant splits")
    parser.add_argument("--models", nargs="+", choices=("ridge", "hgb"), default=["ridge", "hgb"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    if not 0 < args.min_valid <= 1 or args.min_beats < 3 or args.repeats < 1:
        parser.error("--min-valid in (0, 1], --min-beats >= 3, --repeats >= 1")
    return args


def number(text):
    try:
        value = float(str(text).replace("%", ""))
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) else value


def read_meta(path):
    """{SID: dict(AHI, BMI, age, sex_F, arousal_index, cardiac, SaO2)}; participants missing a value are left out."""
    out = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            sid = (row.get("SID") or "").strip()
            sex = (row.get("GENDER") or "").strip().upper()[:1]
            values = dict(AHI=number(row.get("AHI")), BMI=number(row.get("BMI")), age=number(row.get("AGE")),
                          arousal_index=number(row.get("Arousal Index")), SaO2=number(row.get("Mean_SaO2")),
                          sex_F=1.0 if sex == "F" else 0.0 if sex == "M" else None,
                          cardiac=float(bool(re.search(r"arrhythmia|\bcad\b|diabetes",
                                                       row.get("MEDICAL_HISTORY") or "", re.I))))
            if sid and all(v is not None for v in values.values()):
                out[sid] = values
    return out


def beat_features(window, min_beats):
    """(mean IBI ms, SDNN ms, RMSSD ms) from whole beats inside valid stretches, or None."""
    edges = np.flatnonzero(np.diff(window) != 0) + 1
    starts = np.concatenate([[0], edges])
    ends = np.concatenate([edges, [window.size]])
    values = window[starts]
    beats, diffs = [], []
    stretch = []
    for i, (s, e, v) in enumerate(zip(starts, ends, values)):
        whole = s > 0 and e < window.size and v > 0 and values[i - 1] > 0 and (i + 1 < len(values) and values[i + 1] > 0)
        if v > 0 and whole:
            # consecutive beats with the same IBI (common: PPG peaks sit on a 20 ms grid) form one run
            stretch.extend([float(v)] * max(1, int(round((e - s) / (v * 25.0)))))
        else:
            if len(stretch) > 1:
                diffs.extend(np.diff(stretch))
            beats.extend(stretch)
            stretch = []
    if len(stretch) > 1:
        diffs.extend(np.diff(stretch))
    beats.extend(stretch)
    if len(beats) < min_beats or len(diffs) < min_beats - 1:
        return None
    beats = np.asarray(beats) * 1000.0
    return (float(beats.mean()), float(beats.std(ddof=1)), float(np.sqrt(np.mean(np.square(np.asarray(diffs) * 1000.0)))))


def night_rows(path, min_valid, min_beats):
    """Rows (one per usable scored epoch) of a night: stage, hours since sleep onset, features."""
    z = np.load(path, allow_pickle=True)
    data = np.asarray(z["data"], dtype=np.float64).reshape(-1)
    stages = np.asarray(z["stages"]).reshape(-1)
    n = data.size // EPOCH
    labels = [STAGE_MAP.get(int(c), -1) for c in stages[:n * EPOCH:EPOCH]]
    sleep = [k for k, s in enumerate(labels) if s in (1, 2, 3)]
    onset = sleep[0] if sleep else 0
    rows = []
    for k, stage in enumerate(labels):
        if stage < 0:
            continue
        window = data[k * EPOCH:(k + 1) * EPOCH]
        if np.mean(window > 0) < min_valid:
            continue
        f = beat_features(window, min_beats)
        if f is None or f[1] <= 0 or f[2] <= 0:
            continue
        rows.append(dict(stage=stage, hours_since_onset=(k - onset) * 30 / 3600, mean_ibi=f[0],
                         log_sdnn=math.log(f[1]), log_rmssd=math.log(f[2])))
    return rows


def table(real, meta, min_valid, min_beats):
    """Feature matrix columns (dict of arrays), targets, participant groups."""
    cols, groups = {}, []
    files = sorted(p for p in Path(real).glob("S*.npz") if p.stem in meta)
    for path in files:
        rows = night_rows(path, min_valid, min_beats)
        if len(rows) < 20:
            continue
        night_mean = float(np.median([r["mean_ibi"] for r in rows]))
        night_sdnn = float(np.median([r["log_sdnn"] for r in rows]))
        night_rmssd = float(np.median([r["log_rmssd"] for r in rows]))
        asleep = [r for r in rows if r["stage"] in (1, 2, 3)] or rows
        sleep_mean = float(np.median([r["mean_ibi"] for r in asleep]))
        sleep_sdnn = float(np.median([r["log_sdnn"] for r in asleep]))
        m = meta[path.stem]
        for r in rows:
            values = dict(stage_W=float(r["stage"] == 0), stage_Light=float(r["stage"] == 1),
                          stage_Deep=float(r["stage"] == 2), stage_REM=float(r["stage"] == 3),
                          AHI=m["AHI"], BMI=m["BMI"], age=m["age"], sex_F=m["sex_F"],
                          hours_since_onset=r["hours_since_onset"], arousal_index=m["arousal_index"],
                          cardiac=m["cardiac"], SaO2=m["SaO2"], night_mean_ibi=night_mean, night_log_sdnn=night_sdnn,
                          night_mean_ibi_sleep=sleep_mean, night_log_sdnn_sleep=sleep_sdnn,
                          mean_ibi_raw=r["mean_ibi"], log_sdnn_raw=r["log_sdnn"], log_rmssd_raw=r["log_rmssd"],
                          mean_ibi_within=r["mean_ibi"] - night_mean, log_sdnn_within=r["log_sdnn"] - night_sdnn,
                          log_rmssd_within=r["log_rmssd"] - night_rmssd)
            for key, value in values.items():
                cols.setdefault(key, []).append(value)
            groups.append(path.stem)
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}, np.asarray(groups)


def feature_sets(which="all"):
    sets = {"stage": ("stage",), "current": CURRENT}
    if which == "all":
        for x in CURRENT:
            sets[f"current - {x}"] = tuple(c for c in CURRENT if c != x)
        for y in CANDIDATES:
            sets[f"current + {y}"] = CURRENT + (y,)
        sets["current + all candidates"] = CURRENT + CANDIDATES
    else:
        sets["current + baseline"] = CURRENT + ("baseline",)
    sets.update(PROPOSED)
    return sets


def model(kind, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.1, max_leaf_nodes=31, random_state=seed)


def cv_r2(X, y, groups, kind, repeats, seed):
    """Out-of-fold R^2 per repeat (GroupKFold over a random relabelling of the participants)."""
    from sklearn.model_selection import GroupKFold

    unique, inverse = np.unique(groups, return_inverse=True)
    scores = []
    for r in range(repeats):
        rng = np.random.default_rng(seed + r)
        g = rng.permutation(len(unique))[inverse]             # a random relabelling: a different participant split
        pred = np.empty_like(y)
        for train, test in GroupKFold(n_splits=min(5, len(unique))).split(X, y, g):
            pred[test] = model(kind, seed + r).fit(X[train], y[train]).predict(X[test])
        scores.append(1.0 - float(np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)))
    return scores


def main(argv=None):
    args = parse_args(argv)
    meta = read_meta(args.meta)
    cols, groups = table(args.real, meta, args.min_valid, args.min_beats)
    if not groups.size:
        raise SystemExit(f"no usable nights: is {args.real} the real night folder, with participants in {args.meta}?")
    people = len(np.unique(groups))
    print(f"{people} participants, {groups.size} epochs; cross-validation by participant, 5 folds x {args.repeats} "
          f"repeats; out-of-fold R^2 (mean ± SD over repeats)")
    sets = feature_sets(args.sets)
    result = dict(participants=people, epochs=int(groups.size), repeats=args.repeats, r2={})
    for kind in args.models:
        result["r2"][kind] = {}
        print(f"\n== {kind}: R^2  (raw = between + within people; within = minus the participant's night median)")
        print(f"{'conditions':28s} " + " ".join(f"{t:>17s}" for t in TARGETS))
        for name, keys in sets.items():
            X = np.column_stack([cols[c] for k in keys for c in COLUMNS[k]])
            cells, stats = [], {}
            for target in TARGETS:
                s = cv_r2(X, cols[target], groups, kind, args.repeats, args.seed)
                stats[target] = dict(mean=statistics.fmean(s), sd=statistics.stdev(s) if len(s) > 1 else 0.0)
                cells.append(f"{stats[target]['mean']:+.3f} ± {stats[target]['sd']:.3f}")
            result["r2"][kind][name] = stats
            print(f"{name:28s} " + " ".join(f"{c:>17s}" for c in cells), flush=True)
        base = result["r2"][kind]["current"]
        print(f"-- {kind}: change against current (drop: importance of a current condition; add: gain of a candidate)")
        for name in sets:
            if name != "current":
                print(f"{name:28s} " + " ".join(
                    f"{result['r2'][kind][name][t]['mean'] - base[t]['mean']:>+17.3f}" for t in TARGETS))
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "condition_r2.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"\nwritten: {args.output_dir / 'condition_r2.json'}")
    return result


if __name__ == "__main__":
    main()
