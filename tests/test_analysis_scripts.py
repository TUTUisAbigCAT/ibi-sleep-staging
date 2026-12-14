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


def test_trend_calibration_keeps_the_generators_own_window_changes(tmp_path):
    import calibrate_generated

    rng = np.random.default_rng(4)
    (tmp_path / "real").mkdir(); (tmp_path / "gen_fold0").mkdir()
    n = 960
    stages = rng.choice([0, 2, 3, 4], n)
    r_means = 0.9 + 0.05 * np.sin(np.arange(n) / 50)
    real = ibi_night(tmp_path / "real" / "S001.npz", r_means, np.full(n, 0.06), rng, stages)
    drift = np.linspace(0.0, 0.08, n)
    bump = np.where(stages == 3, 0.02, 0.0)                           # the generator's own stage-3 change
    ibi_night(tmp_path / "gen_fold0" / "S001.npz", r_means + drift + bump, np.full(n, 0.03), rng, stages)
    folds = tmp_path / "folds.json"
    folds.write_text(json.dumps(dict(folds=[dict(fold=0, train=["S001"], val=[], test=[])])))

    def run(smooth):
        with contextlib.redirect_stdout(io.StringIO()):
            calibrate_generated.main(["--folds", str(folds), "--real", str(tmp_path / "real"), "--generated",
                                      str(tmp_path / "gen_fold{fold}"), "--output-dir",
                                      str(tmp_path / f"cal_{smooth}" / "fold{fold}"), "--smooth", smooth])
        with np.load(tmp_path / f"cal_{smooth}" / "fold0" / "S001.npz") as z:
            assert json.loads(str(z["calibration"]))["smooth"] == smooth
            return z["data"].reshape(-1, EPOCH).astype(float)

    gap = {}
    for smooth in ("1", "21", "night"):
        cal = run(smooth)
        assert np.allclose(cal.std(1), 0.06, atol=2e-3)                 # the spread set in every case
        gap[smooth] = cal.mean(1) - real.mean(1)
    assert np.abs(gap["1"]).max() < 1e-4                               # each window: the real values
    for smooth in ("21", "night"):                                     # trend: the stage-3 change stays
        stage3 = gap[smooth][stages == 3].mean() - gap[smooth][stages != 3].mean()
        assert stage3 == pytest.approx(0.02, abs=0.003)
    early, late = gap["21"][20:120].mean(), gap["21"][-120:-20].mean()
    assert abs(late - early) < 0.005                                   # the drift is gone with a 10-min trend
    early, late = gap["night"][:100].mean(), gap["night"][-100:].mean()
    assert late - early == pytest.approx(0.07, abs=0.01)               # a night-level shift leaves the drift
    with pytest.raises(SystemExit):
        calibrate_generated.parse_args(["--folds", "f", "--real", "r", "--generated", "g{fold}",
                                        "--output-dir", "o{fold}", "--smooth", "20"])


def test_stretched_nights_take_their_source_epochs_real_windows(tmp_path):
    import calibrate_generated

    rng = np.random.default_rng(6)
    (tmp_path / "real").mkdir(); (tmp_path / "long_fold0").mkdir()
    n = 400
    stages = rng.choice([0, 2, 3, 4], n)
    r_means = 0.9 + 0.05 * np.sin(np.arange(n) / 40) + rng.normal(0, 0.03, n)
    real = ibi_night(tmp_path / "real" / "S001.npz", r_means, rng.uniform(0.03, 0.08, n), rng, stages)
    rows = np.concatenate([[k, k] if stages[k] == 3 else [k] for k in range(n)])   # Deep epochs twice
    rows = rows[rows != 7]                                            # and one epoch dropped
    m = len(rows)
    z = rng.standard_normal((m, EPOCH))
    gen = 1.0 + rng.normal(0, 0.07, m)[:, None] + 0.03 * z
    gen[3] = 0.0                                                      # an invalid generated window
    np.savez_compressed(tmp_path / "long_fold0" / "S001.npz", data=gen.reshape(-1, 1).astype(np.float32),
                        stages=np.repeat(stages[rows], EPOCH), fs=np.array(25), epoch_index=rows + 5)
    folds = tmp_path / "folds.json"
    folds.write_text(json.dumps(dict(folds=[dict(fold=0, train=["S001"], val=[], test=[])])))

    def run(out, *extra):
        with contextlib.redirect_stdout(io.StringIO()):
            calibrate_generated.main(["--folds", str(folds), "--real", str(tmp_path / "real"), "--generated",
                                      str(tmp_path / "long_fold{fold}"), "--output-dir", str(tmp_path / out),
                                      *extra])

    run("cal{fold}")
    with np.load(tmp_path / "cal0" / "S001.npz") as z:
        cal = z["data"].reshape(-1, EPOCH).astype(float)
        assert np.array_equal(z["epoch_index"], rows + 5) and cal.shape == (m, EPOCH)
    keep = np.arange(m) != 3
    assert np.allclose(cal[keep].mean(1), real[rows][keep].mean(1), atol=1e-4)   # each: its source epoch's
    assert np.allclose(cal[keep].std(1), real[rows][keep].std(1), atol=1e-4)
    assert (cal[3] == 0).all()
    first, second = np.flatnonzero(rows == rows[np.diff(rows, prepend=-1) == 0][0])
    assert not np.allclose(cal[first], cal[second])                   # a repeat keeps its own beats
    report = json.loads((tmp_path / "cal0" / "calibration.json").read_text())["nights"]["S001"]
    assert report["stretched"] and report["repeated_windows"] == int((stages == 3).sum())
    assert report["changed"] == m - 1

    with pytest.raises(SystemExit, match="only --smooth 1"):           # checked before anything is written
        run("trend{fold}", "--smooth", "21")
    assert not (tmp_path / "trend0").exists()
    wrong = np.load(tmp_path / "long_fold0" / "S001.npz")
    bad_stages = np.repeat(np.where(stages[rows] == 3, 2, stages[rows]), EPOCH)
    (tmp_path / "bad_fold0").mkdir()
    np.savez_compressed(tmp_path / "bad_fold0" / "S001.npz", data=wrong["data"], stages=bad_stages,
                        fs=np.array(25), epoch_index=rows + 5)
    with pytest.raises(SystemExit, match="stages differ"):
        with contextlib.redirect_stdout(io.StringIO()):
            calibrate_generated.main(["--folds", str(folds), "--real", str(tmp_path / "real"), "--generated",
                                      str(tmp_path / "bad_fold{fold}"), "--output-dir", str(tmp_path / "b{fold}")])
    (tmp_path / "donor_fold0").mkdir()
    np.savez_compressed(tmp_path / "donor_fold0" / "S001.npz", data=wrong["data"], stages=wrong["stages"],
                        fs=np.array(25), epoch_index=rows + 5, donor=np.array("S009"))
    with pytest.raises(SystemExit, match="hypnogram-transfer"):
        with contextlib.redirect_stdout(io.StringIO()):
            calibrate_generated.main(["--folds", str(folds), "--real", str(tmp_path / "real"), "--generated",
                                      str(tmp_path / "donor_fold{fold}"), "--output-dir", str(tmp_path / "d{fold}")])
    assert not (tmp_path / "b0").exists() and not (tmp_path / "d0").exists()


def test_model_calibration_takes_the_real_level_without_its_short_term_part(tmp_path):
    import calibrate_generated
    import window_level_diagnosis as wld
    from test_window_level_diagnosis import CONTRAST, stage_bouts

    rng = np.random.default_rng(5)
    (tmp_path / "real").mkdir(); (tmp_path / "gen_fold0").mkdir()
    n = 720
    stages = stage_bouts(rng, n)
    contrast = np.array([CONTRAST[s] for s in stages])
    real_means = 0.95 + 0.05 * np.sin(np.arange(n) / 70) + contrast + rng.normal(0, 0.03, n)   # 30 ms short-term
    real = ibi_night(tmp_path / "real" / "S001.npz", real_means, np.full(n, 0.05), rng, stages)
    gen_means = 0.95 + 0.5 * contrast + rng.normal(0, 0.07, n)        # its own 70 ms window-to-window jumps
    ibi_night(tmp_path / "gen_fold0" / "S001.npz", gen_means, np.full(n, 0.06), rng, stages)
    folds = tmp_path / "folds.json"
    folds.write_text(json.dumps(dict(folds=[dict(fold=0, train=["S001"], val=[], test=[])])))
    with contextlib.redirect_stdout(io.StringIO()):
        calibrate_generated.main(["--folds", str(folds), "--real", str(tmp_path / "real"), "--generated",
                                  str(tmp_path / "gen_fold{fold}"), "--output-dir", str(tmp_path / "model{fold}"),
                                  "--smooth", "model"])
    with np.load(tmp_path / "model0" / "S001.npz") as z:
        cal = z["data"].reshape(-1, EPOCH).astype(float)
        assert json.loads(str(z["calibration"]))["smooth"] == "model"
    names = np.array([wld.CLASSES[int(c)] for c in stages])
    parts = wld.split(real.mean(1), names, np.arange(n) + 5, 10, 240, 5)
    target = real.mean(1) - parts["rest"]
    assert np.abs(cal.mean(1) - target).max() < 1e-4                  # the real level without its rest
    gap = cal.mean(1) - real.mean(1)
    assert np.corrcoef(gap, parts["rest"])[0, 1] < -0.99               # what is missing is the short-term part
    assert np.std(gap) * 1000 == pytest.approx(np.std(parts["rest"]) * 1000, rel=0.01)
    assert np.allclose(cal.std(1), 0.05, atol=0.003)                   # the spread: a constant real SD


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
    assert all(abs(h["rmssd_ratio"] - 0.5) < 0.05 for h in hours)         # half the beat-to-beat variation too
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


def test_export_stage_examples(tmp_path):
    """Typical stable, fully valid epochs per stage; the CSV redraws the step signal exactly."""
    import csv as csv_module
    import export_stage_examples as ex

    rng = np.random.default_rng(3)
    level = {0: 0.80, 1: 0.90, 2: 0.95, 3: 1.05, 4: 0.85}

    def make(path, codes, gap=None):
        data = []
        for k, code in enumerate(codes):
            beats, t = [], 0.0
            while t < 30.0:
                b = level[code] + 0.02 * rng.standard_normal()
                beats.append(b)
                t += b
            window = np.repeat(beats, [max(1, round(b * 25)) for b in beats])[:750]
            window = np.pad(window, (0, 750 - len(window)), mode="edge")
            if gap == k:
                window[100:200] = 0.0
            data.append(window)
        np.savez_compressed(path, data=np.concatenate(data).astype(np.float32)[:, None],
                            stages=np.repeat(np.asarray(codes), 750), fs=np.array(25))

    real = tmp_path / "real"
    real.mkdir()
    long_run = [0] * 7 + [2] * 9 + [3] * 7 + [4] * 7 + [1] * 3
    make(real / "S001.npz", long_run)
    make(real / "S002.npz", [0] * 6 + [2] * 5 + [3] * 5 + [4] * 5, gap=2)   # S002: W at epoch 2 invalid
    make(real / "S003.npz", [0] * 5 + [2] * 5 + [4] * 5)                    # no Deep: left out
    make(real / "S001__copy.npz", long_run)                                 # generated copies are skipped
    out = tmp_path / "examples.csv"
    with contextlib.redirect_stdout(io.StringIO()) as log:
        result = ex.main(["--real", str(real), "--output", str(out)])
    assert result["participant"] == "S001" and result["participants"] == 2
    text = log.getvalue()
    lines = {}
    for l in text.splitlines():                                            # the first table: all participants
        if l.split() and l.split()[0] in ("W", "Light", "Deep", "REM"):
            lines.setdefault(l.split()[0], l.split())
    assert float(lines["W"][1]) < 0 < float(lines["Deep"][1])              # W shortest IBI, Deep longest

    z2 = np.load(real / "S002.npz")
    counts = {}
    cands = ex.candidates(z2["data"].reshape(-1), z2["stages"], 2, 0.9, counts)
    assert [k for k, _ in cands[0]] == [3]                                  # stable W: 2 (13 % invalid) and 3
    assert counts[0] == [6, 2, 1, 1]                                        # epochs, stable, valid, fully valid
    loose = ex.candidates(z2["data"].reshape(-1), z2["stages"], 2, 0.8)
    assert [k for k, _ in loose[0]] == [2, 3]                               # 87 % valid passes 0.8
    assert "N3" in text and "+fully_valid" in text
    assert [k for k, _ in cands[2]] == [8]                                  # only the middle of a 5-epoch run

    rows = list(csv_module.DictReader(out.open()))
    assert {r["stage"] for r in rows} == {"W", "Light", "Deep", "REM"}
    z = np.load(real / "S001.npz")
    for stage in ("W", "Deep"):
        part = [r for r in rows if r["stage"] == stage]
        epoch = int(part[0]["epoch"])
        window = z["data"].reshape(-1)[epoch * 750:(epoch + 1) * 750] * 1000
        times = [round(float(r["t_s"]) * 25) for r in part]
        redrawn = np.repeat([float(r["ibi_ms"]) for r in part[:-1]], np.diff(times))
        assert np.allclose(redrawn, window, atol=0.06)
        assert times[-1] == 750
    with pytest.raises(SystemExit):
        ex.main(["--real", str(real), "--output", str(out)])                # never overwritten


def test_stage_example_features_skip_gaps():
    import export_stage_examples as ex

    w = np.repeat([0.9, 1.0, 0.0, 1.1, 0.95], 150).astype(float)      # a gap between the 2nd and 3rd beat
    f = ex.features(w)
    assert f["mean"] == pytest.approx(987.5)                            # valid samples only
    assert f["rmssd"] == pytest.approx(np.sqrt((100 ** 2 + 150 ** 2) / 2))  # no difference across the gap
