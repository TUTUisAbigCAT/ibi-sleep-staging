"""compare_arms.py, calibrate_generated.py and ibi_drift.py on small synthetic files."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

EPOCH = 750


def ibi_night(path, means, sds, rng, stages, invalid=()):
    """A night whose window k has mean means[k] and SD sds[k] (seconds); windows in invalid are all 0."""
    n = len(means)
    data = np.empty((n, EPOCH))
    for k in range(n):
        z = rng.standard_normal(EPOCH)
        data[k] = means[k] + sds[k] * (z - z.mean()) / z.std()
    for k in invalid:
        data[k] = 0.0
    stages = np.repeat(stages, EPOCH)
    np.savez_compressed(path, data=data.reshape(-1, 1).astype(np.float32), stages=stages, fs=np.array(25),
                        epoch_index=np.arange(n) + 5, ahi=np.array(3.0))
    return data


@pytest.fixture()
def nights(tmp_path):
    rng = np.random.default_rng(1)
    real, gen = tmp_path / "real", tmp_path / "gen_fold0"
    real.mkdir(); gen.mkdir()
    n = 960                                                           # 8 hours
    for sid in ("S001", "S002"):
        r_means = 0.9 + 0.05 * np.sin(np.arange(n) / 50)
        stages = rng.choice([0, 2, 3, 4], n)
        ibi_night(real / f"{sid}.npz", r_means, np.full(n, 0.06), rng, stages)
        drift = np.linspace(0.0, 0.08, n)                            # the generated level drifts away
        ibi_night(gen / f"{sid}.npz", r_means + drift, np.full(n, 0.03), rng, stages, invalid=(10, 11))
    folds = tmp_path / "folds.json"
    folds.write_text(json.dumps(dict(folds=[dict(fold=0, train=["S001", "S002"], val=[], test=[])])))
    return tmp_path, folds


def test_calibration_matches_the_real_windows(nights):
    import calibrate_generated

    folder, folds = nights
    args = ["--folds", str(folds), "--real", str(folder / "real"), "--generated", str(folder / "gen_fold{fold}"),
            "--output-dir", str(folder / "cal_fold{fold}")]
    with contextlib.redirect_stdout(io.StringIO()):
        calibrate_generated.main(args)
    with np.load(folder / "cal_fold0" / "S001.npz") as z:
        cal = z["data"].reshape(-1, EPOCH).astype(float)
        assert "calibration" in z.files and z["stages"].size == cal.size
    with np.load(folder / "real" / "S001.npz") as z:
        real = z["data"].reshape(-1, EPOCH).astype(float)
    keep = np.ones(len(cal), bool)
    keep[[10, 11]] = False
    assert np.allclose(cal[keep].mean(1), real[keep].mean(1), atol=1e-4)
    assert np.allclose(cal[keep].std(1), real[keep].std(1), atol=1e-4)
    assert (cal[[10, 11]] == 0).all()                                  # invalid windows stay invalid
    report = json.loads((folder / "cal_fold0" / "calibration.json").read_text())
    assert report["nights"]["S001"]["changed"] == len(cal) - 2
    assert report["nights"]["S001"]["median_scale"] == pytest.approx(2.0, rel=0.01)
    with pytest.raises(SystemExit):                                    # never overwritten
        calibrate_generated.main(args)
    with contextlib.redirect_stdout(io.StringIO()):                    # the level only
        calibrate_generated.main(args[:-1] + [str(folder / "mean_fold{fold}"), "--match", "mean"])
    with np.load(folder / "mean_fold0" / "S001.npz") as z:
        level = z["data"].reshape(-1, EPOCH).astype(float)
    assert np.allclose(level[keep].mean(1), real[keep].mean(1), atol=1e-4)
    assert np.allclose(level[keep].std(1), 0.03, atol=1e-3)


def test_drift_by_hour(nights):
    import ibi_drift

    folder, folds = nights
    with contextlib.redirect_stdout(io.StringIO()):
        out = ibi_drift.main(["--folds", str(folds), "--real", str(folder / "real"),
                              "--generated", f"gen={folder / 'gen_fold{fold}'}", "--hours", "8"])
    hours = out["gen"]["hours"]
    assert len(hours) == 8
    offsets = [h["abs_offset_ms"] for h in hours]
    assert offsets == sorted(offsets) and offsets[-1] > 60 and offsets[0] < 10   # drift shows up
    assert all(abs(h["sd_ratio"] - 0.5) < 0.01 for h in hours)
    with pytest.raises(SystemExit):
        ibi_drift.main(["--folds", str(folds), "--real", str(folder / "real"), "--generated", "bad"])


def test_compare_arms(tmp_path):
    import compare_arms

    run = tmp_path / "run"
    kappas = dict(real=[0.25, 0.18, 0.21], better=[0.26, 0.20, 0.20])
    for arm, ks in kappas.items():
        for s, k in enumerate(ks):
            d = run / arm / f"seed{s}"
            d.mkdir(parents=True)
            conf = [[50, 10, 0, 0], [10, 300, 20, 10], [0, 30, 10, 0], [0, 20, 0, 40]]
            d.joinpath("results.json").write_text(json.dumps(dict(
                arm=arm, seed=s, classes=["W", "Light", "Deep", "REM"],
                pooled=dict(kappa=k, macro_f1=0.4, f1=[0.5, 0.7, 0.2, 0.3], confusion=conf),
                per_fold=[dict(fold=0, kappa=k), dict(fold=1, kappa=k + 0.1)])))
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        out = compare_arms.main([str(run), "--arms", "real", "better", "missing"])
    entry = out["summary"]["better"]["kappa"]
    assert entry["diff"] == pytest.approx(np.mean([0.01, 0.02, -0.01]))
    assert (entry["higher"], entry["shared"]) == (2, 3)
    assert out["missing"] == ["missing"]
    assert out["folds"]["real"][1] == pytest.approx(np.mean(kappas["real"]) + 0.1)
    assert out["classes"]["real"]["recall"][0] == pytest.approx(150 / 180)
    assert "+0.007 2/3" in printed.getvalue()
