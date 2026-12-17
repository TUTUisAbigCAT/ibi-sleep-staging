"""condition_r2.py on synthetic nights whose IBI depends on known conditions."""
from __future__ import annotations

import contextlib
import io

import numpy as np


def epoch_window(rng, mu, sd):
    out, pos = np.zeros(750), 0
    while pos < 750:
        ibi = max(0.4, rng.normal(mu, sd))
        n = int(round(ibi * 25))
        out[pos:pos + n] = ibi
        pos += n
    return out


def make_data(root, people=30, epochs=120):
    rng = np.random.default_rng(0)
    rows = ["SID,AGE,GENDER,BMI,OAHI,AHI,Mean_SaO2,Arousal Index,MEDICAL_HISTORY,Sleep_Disorders"]
    for i in range(people):
        sid = f"S{i + 2:03d}"
        arousal = float(rng.uniform(5, 80))
        rows.append(f"{sid},{rng.uniform(20, 80):.1f},{'F' if i % 2 else 'M'},{rng.uniform(20, 45):.0f},5,"
                    f"{rng.uniform(0, 60):.0f},{rng.uniform(90, 98):.0f}%,{arousal:.0f},None,None")
        stages = np.where(np.arange(epochs) < 6, 0, rng.choice([1, 2, 3, 4], epochs))   # W first, then sleep
        windows = []
        for k, s in enumerate(stages):
            hours = (k - 6) * 30 / 3600
            mu = 0.8 + 0.004 * (arousal - 40) + 0.06 * hours + (0.05 if s == 3 else 0.0)
            sd = 0.06 if s == 4 else 0.03
            windows.append(epoch_window(rng, mu, sd))
        data = np.concatenate(windows).astype(np.float32)[:, None]
        np.savez_compressed(root / f"{sid}.npz", data=data, stages=np.repeat(stages, 750), fs=np.array(25))
    (root / "info.csv").write_text("\n".join(rows) + "\n")


def test_known_effects_are_found(tmp_path):
    import condition_r2

    make_data(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        out = condition_r2.main(["--real", str(tmp_path), "--meta", str(tmp_path / "info.csv"), "--repeats", "1",
                                 "--models", "ridge", "--output-dir", str(tmp_path / "out")])
    r2 = {name: {t: v["mean"] for t, v in d.items()} for name, d in out["r2"]["ridge"].items()}
    assert out["participants"] == 30 and out["epochs"] > 3000
    assert r2["current + arousal"]["mean_ibi_raw"] > r2["current"]["mean_ibi_raw"] + 0.3      # person-level driver
    assert r2["current + time"]["mean_ibi_within"] > r2["current"]["mean_ibi_within"] + 0.2  # within-night driver
    assert r2["current - stage"]["log_rmssd_within"] < r2["current"]["log_rmssd_within"] - 0.2  # REM varies more
    assert abs(r2["current + SaO2"]["mean_ibi_raw"] - r2["current"]["mean_ibi_raw"]) < 0.05    # no effect
    assert r2["current + baseline"]["mean_ibi_raw"] > 0.8                                     # baseline ~ identity
    assert (tmp_path / "out" / "condition_r2.json").is_file() and "Light" not in printed.getvalue().split("\n")[0]


def test_beat_features_skip_cut_beats_and_gaps():
    import condition_r2

    w = np.zeros(750)
    w[:10] = 0.8                                   # cut at the start: not a whole beat
    pos = 10
    for v in [0.9, 1.0, 0.9, 1.0, 0.9, 1.0, 0.9, 1.0, 0.9, 1.0, 0.9, 1.0]:
        n = int(round(v * 25)); w[pos:pos + n] = v; pos += n
    w[pos:pos + 30] = 0.0                          # gap
    pos += 30
    for v in [0.8] * 12:
        n = 20; w[pos:pos + n] = v; pos += n
    f = condition_r2.beat_features(w, 10)
    assert f is not None
    mean, sdnn, rmssd = f
    assert 850 < mean < 1000 and rmssd > 0
    assert condition_r2.beat_features(np.zeros(750), 10) is None


def test_equal_consecutive_beats_are_counted_one_by_one():
    import condition_r2

    w = np.zeros(750)
    w[:10] = 0.9                                   # cut beat
    w[10:410] = 0.8                                # 20 beats of exactly 0.8 s (20 samples each): one run
    w[410:435] = 1.0                               # a whole beat that closes the run
    w[435:] = 0.7                                  # cut at the end
    mean, sdnn, rmssd = condition_r2.beat_features(w, 10)
    assert abs(mean - (20 * 800 + 1000) / 21) < 1e-6
    assert abs(rmssd - np.sqrt(200.0 ** 2 / 20)) < 1e-6          # 19 zero steps and one of 200 ms


def test_proposed_sets(tmp_path):
    import condition_r2

    make_data(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        out = condition_r2.main(["--real", str(tmp_path), "--meta", str(tmp_path / "info.csv"), "--repeats", "1",
                                 "--models", "ridge", "--sets", "proposed"])
    r2 = {name: {t: v["mean"] for t, v in d.items()} for name, d in out["r2"]["ridge"].items()}
    assert set(r2) == {"stage", "current", "current + baseline", "stage + baseline", "stage + sex + baseline",
                       "stage + baseline + time", "stage + sex + baseline + time",
                       "stage + sex + baseline(sleep) + time"}
    assert r2["stage + baseline"]["mean_ibi_raw"] > 0.8                                    # baseline ~ person level
    assert r2["stage + baseline + time"]["mean_ibi_within"] > r2["stage + baseline"]["mean_ibi_within"] + 0.2
    assert r2["stage + sex + baseline(sleep) + time"]["mean_ibi_raw"] > 0.8
