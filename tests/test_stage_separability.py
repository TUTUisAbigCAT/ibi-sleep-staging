"""Deep vs Light in real and generated nights (experiments/stage_separability.py): a generator that gets Deep right,
one that gets it backwards, and stretched nights whose new Deep repeats look like the first copies."""
from __future__ import annotations

import contextlib
import io
import json

import numpy as np

import stage_separability as ss

EPOCH = 750
MEAN = {0: 0.88, 1: 0.95, 2: 0.95, 3: 0.98, 4: 0.93}
SD = {0: 0.08, 1: 0.05, 2: 0.05, 3: 0.03, 4: 0.06}
WRONG_SD = {**SD, 3: 0.08}                                   # this generator's Deep varies like W


def stage_bouts(rng, n):
    out = []
    while len(out) < n:
        out += [int(rng.choice([0, 1, 2, 2, 3, 4]))] * int(rng.integers(5, 25))
    return np.array(out[:n])


def night(path, stages, rng, sd=SD, index=None):
    means = np.array([MEAN[s] for s in stages]) + rng.normal(0, 0.01, len(stages))
    sds = np.array([sd[s] for s in stages]) * rng.uniform(0.85, 1.15, len(stages))
    z = rng.standard_normal((len(stages), EPOCH))
    data = means[:, None] + sds[:, None] * (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)
    index = np.arange(len(stages)) if index is None else index
    np.savez_compressed(path, data=data.reshape(-1, 1).astype(np.float32), stages=np.repeat(stages, EPOCH),
                        fs=np.array(25), epoch_index=index)


def test_good_wrong_and_stretched_generators(tmp_path):
    rng = np.random.default_rng(1)
    sids = [f"S{p:03d}" for p in range(16)]
    folds = [dict(fold=0, train=sids[:12], val=[], test=sids[12:]),
             dict(fold=1, train=sids[4:], val=[], test=sids[:4])]
    (tmp_path / "folds.json").write_text(json.dumps(dict(folds=folds)))
    (tmp_path / "real").mkdir()
    hyp = {s: stage_bouts(rng, 240) for s in sids}
    for s in sids:
        night(tmp_path / "real" / f"{s}.npz", hyp[s], rng)
    for f in folds:
        for kind in ("good", "wrong"):
            (tmp_path / f"{kind}{f['fold']}").mkdir()
        for s in f["train"]:
            night(tmp_path / f"good{f['fold']}" / f"{s}.npz", hyp[s], rng)
            night(tmp_path / f"wrong{f['fold']}" / f"{s}.npz", hyp[s], rng, sd=WRONG_SD)
    (tmp_path / "long0").mkdir()                                     # fold 1 still generating
    for s in folds[0]["train"]:
        rows = np.concatenate([[k, k] if hyp[s][k] == 3 else [k] for k in range(len(hyp[s]))])
        night(tmp_path / "long0" / f"{s}.npz", hyp[s][rows], rng, index=rows)

    with contextlib.redirect_stdout(io.StringIO()):
        out = ss.main(["--folds", str(tmp_path / "folds.json"), "--real", str(tmp_path / "real"),
                       "--generated", f"good={tmp_path / 'good{fold}'}", f"wrong={tmp_path / 'wrong{fold}'}",
                       f"long={tmp_path / 'long{fold}'}", "--output", str(tmp_path / "o.json")])
    assert out["generated_found"] == {"good": 16, "wrong": 16, "long": 12}
    within = out["within_night"]
    assert within["real"]["log_sd"]["auc"] < 0.15 and within["good"]["log_sd"]["auc"] < 0.15
    assert within["wrong"]["log_sd"]["auc"] > 0.85                   # backwards
    probe = out["probe"]
    assert probe["real"]["auc"]["mean"] > 0.9 and probe["good"]["auc"]["mean"] > 0.9
    assert probe["real+good"]["auc"]["mean"] > 0.9
    assert probe["wrong"]["auc"]["mean"] < 0.3                       # learns the wrong direction
    assert probe["long"]["folds"] == [0] and probe["real+long"]["folds"] == [0]
    assert probe["long"]["share"]["mean"] > 1.5 * probe["good"]["share"]["mean"]
    assert probe["real+long"]["share"]["mean"] > probe["real"]["share"]["mean"]
    repeats = out["repeats"]
    assert set(repeats) == {"long"} and repeats["long"]["log_sd"]["n"] >= 10
    assert abs(repeats["long"]["log_sd"]["auc"] - 0.5) < 0.1 and abs(repeats["long"]["mean"]["auc"] - 0.5) < 0.1
    assert (tmp_path / "o.json").is_file()


def test_auc_counts_ties_half():
    assert ss.auc([1, 2, 3], [0, 0]) == 1.0
    assert ss.auc([0, 0], [1, 2]) == 0.0
    assert ss.auc([1, 1], [1, 1]) == 0.5
    assert np.isnan(ss.auc([], [1]))
