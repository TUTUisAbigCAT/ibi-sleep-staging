"""Stage contrasts and the split of the window level (experiments/window_level_diagnosis.py) on synthetic nights
whose generator gets half of every stage contrast and its own slow course."""
from __future__ import annotations

import contextlib
import io
import json

import numpy as np

import window_level_diagnosis as wld

EPOCH = 750
CONTRAST = {0: -0.06, 1: 0.0, 2: 0.0, 3: 0.03, 4: -0.02}           # W, N1, N2, N3, REM vs Light (s)


def stage_bouts(rng, n):
    out = []
    while len(out) < n:
        out += [int(rng.choice([0, 1, 2, 2, 3, 4]))] * int(rng.integers(5, 30))
    return np.array(out[:n])


def night(path, means, sds, stages, rng):
    z = rng.standard_normal((len(means), EPOCH))
    data = means[:, None] + sds[:, None] * (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)
    np.savez_compressed(path, data=data.reshape(-1, 1).astype(np.float32), stages=np.repeat(stages, EPOCH),
                        fs=np.array(25), epoch_index=np.arange(len(means)) + 3)


def test_finds_weak_contrasts_and_the_slow_error(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "real").mkdir(); (tmp_path / "gen1").mkdir()
    n = 600
    for p in range(12):
        stages = stage_bouts(rng, n)
        scale = 0.5 + p / 11                                          # this person's contrasts: 0.5x .. 1.5x
        contrast = np.array([CONTRAST[s] for s in stages]) * scale
        t = np.arange(n)
        real_mean = 0.95 + 0.04 * np.sin(t / 60) + contrast + rng.normal(0, 0.01, n)
        gen_mean = 0.95 + 0.04 * np.cos(t / 45) + 0.5 * contrast + rng.normal(0, 0.01, n)
        sds = np.where(stages == 0, 0.08, 0.05)
        night(tmp_path / "real" / f"S{p:03d}.npz", real_mean, sds, stages, rng)
        night(tmp_path / "gen1" / f"S{p:03d}.npz", gen_mean, sds, stages, rng)
    (tmp_path / "folds.json").write_text(json.dumps(dict(folds=[dict(fold=1)])))
    with contextlib.redirect_stdout(io.StringIO()):
        out = wld.main(["--folds", str(tmp_path / "folds.json"), "--real", str(tmp_path / "real"),
                        "--generated", f"gen={tmp_path / 'gen{fold}'}", "--output", str(tmp_path / "o.json")])
    assert out["generated_found"] == {"gen": 12}
    w = out["contrasts"]["gen"]["mean"]["W"]
    assert abs(w["real"]["mean"] + 60) < 5 and abs(w["ratio"] - 0.5) < 0.1 and w["correlation"] > 0.8
    deep = out["contrasts"]["gen"]["mean"]["Deep"]
    assert abs(deep["real"]["mean"] - 30) < 5 and abs(deep["ratio"] - 0.5) < 0.1
    sd_w = out["contrasts"]["gen"]["sd"]["W"]
    assert abs(sd_w["real"]["mean"] - 30) < 3 and abs(sd_w["ratio"] - 1) < 0.1   # the spread contrast is right
    level = out["real_level"]                                         # built: slow + stage + 10 ms noise
    assert level["slow"]["share"] > 0.3 and level["stage"]["share"] > 0.3
    assert level["medium"]["share"] < 0.1 and level["rest"]["share"] < 0.15
    assert abs(level["rest"]["sd_ms"] - 10) < 2
    error = out["generator_error"]["gen"]                             # other slow course, half the contrasts
    assert error["slow"]["share"] > 0.4 and error["stage"]["share"] > 0.05 and error["stage"]["rms_ms"] > 10
    assert error["medium"]["share"] < 0.1 and abs(error["rest"]["rms_ms"] - 14) < 3
    assert (tmp_path / "o.json").is_file()
