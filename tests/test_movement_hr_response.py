"""Movement-locked IBI (experiments/movement_hr_response.py) on synthetic nights with a known heart response."""
from __future__ import annotations

import contextlib
import io
import json

import numpy as np

import acc_inputs
import movement_hr_response as mhr

START, N_EPOCHS, ACC_START = 100, 120, 90
BURSTS = (300, 900, 1500, 2100, 2700)             # seconds from the night's first epoch
WAKE_BURST = 2100
DIP_S = 0.08                                       # the real heart: IBI 80 ms shorter for 10 s after an onset


def write_files(folder, sid, rng):
    for name in ("real", "gen_fold1", "acc"):
        (folder / name).mkdir(exist_ok=True)
    n_acc = N_EPOCHS + 20
    xyz = np.zeros((n_acc, 750, 3), np.float32)
    xyz[..., 2] = 1.0
    xyz += rng.normal(0, 0.002, xyz.shape).astype(np.float32)
    for t in BURSTS:
        e, s = START + t // 30 - ACC_START, (t % 30) * 25
        xyz[e, s:s + 125, 2] += 0.3 * np.sin(np.arange(125) * 2.0)
    np.savez_compressed(folder / "acc" / f"{sid}.npz", acc_xyz=xyz, epoch_index=np.arange(ACC_START, ACC_START + n_acc))

    per_second = 1.0 + rng.normal(0, 0.01, N_EPOCHS * 30)
    for t in BURSTS:
        per_second[t:t + 10] -= DIP_S
    stages = np.full(N_EPOCHS, 2)
    stages[WAKE_BURST // 30 - 1:WAKE_BURST // 30 + 2] = 0
    night = dict(stages=np.repeat(stages, 750), fs=np.array(25), epoch_index=np.arange(START, START + N_EPOCHS))
    np.savez_compressed(folder / "real" / f"{sid}.npz", data=np.repeat(per_second, 25)[:, None].astype(np.float32),
                        **night)
    flat = 1.0 + rng.normal(0, 0.01, N_EPOCHS * 30)
    np.savez_compressed(folder / "gen_fold1" / f"{sid}.npz", data=np.repeat(flat, 25)[:, None].astype(np.float32),
                        **night)


def test_real_response_is_found_and_generated_has_none(tmp_path):
    rng = np.random.default_rng(0)
    for sid in ("S001", "S002", "S003"):
        write_files(tmp_path, sid, rng)
    (tmp_path / "folds.json").write_text(json.dumps(dict(folds=[dict(fold=1, train=[], val=[], test=[])])))
    acc_inputs._CACHE.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        out = mhr.main(["--folds", str(tmp_path / "folds.json"), "--real", str(tmp_path / "real"),
                        "--acc", str(tmp_path / "acc"), "--generated", str(tmp_path / "gen_fold{fold}"),
                        "--plot", str(tmp_path / "plot.png"), "--output", str(tmp_path / "out.json")])
    assert out["counts"] == dict(participants=3, with_generated=3, onsets=15, sleep_onsets=12)
    real, gen, control = (out["summary"][k] for k in ("real", "generated", "control"))
    assert -90 < real["peak_ms"] < -70 and 0 <= real["peak_lag_s"] <= 9
    assert abs(real["at"][30]) < 5 and abs(real["at"][-10]) < 5               # back to baseline, flat before
    assert abs(gen["peak_ms"]) < 10 and abs(gen["at"][5]) < 5                   # no response in the generated night
    assert abs(control["at"][5]) < 5
    assert out["summary"]["real_sleep"]["participants"] == 3
    assert (tmp_path / "plot.png").stat().st_size > 0 and (tmp_path / "out.json").is_file()


def test_compare_source_on_the_psg_clock_is_shifted(tmp_path):
    rng = np.random.default_rng(1)
    for sid in ("S001", "S002", "S003"):
        write_files(tmp_path, sid, rng)
    extraction = tmp_path / "extraction"
    extraction.mkdir()
    for sid in ("S001", "S002"):                                        # S003 has no ECG file
        per_second = 1.0 + rng.normal(0, 0.01, N_EPOCHS * 30)
        for t in BURSTS:
            per_second[t - 2:t + 8] -= DIP_S                            # the PSG clock runs 2 s ahead of the E4's
        np.savez_compressed(extraction / f"{sid}.npz", ibi_ecg=np.repeat(per_second, 25).reshape(N_EPOCHS, 750),
                            epoch_index=np.arange(START, START + N_EPOCHS),
                            report=np.array(json.dumps(dict(alignment=dict(lag_median_s=2.3)))))
    (tmp_path / "folds.json").write_text(json.dumps(dict(folds=[dict(fold=1)])))
    acc_inputs._CACHE.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        out = mhr.main(["--folds", str(tmp_path / "folds.json"), "--real", str(tmp_path / "real"),
                        "--acc", str(tmp_path / "acc"), "--generated", str(tmp_path / "gen_fold{fold}"),
                        "--compare", f"ecg={extraction}:ibi_ecg", "--plot", str(tmp_path / "plot.png")])
    ecg, real = out["summary"]["ecg"], out["summary"]["real"]
    assert out["clock_shifts_s"] == {"ecg": [2, 2]}
    assert ecg["participants"] == 2 and -90 < ecg["peak_ms"] < -70
    assert abs(ecg["at"][5] - real["at"][5]) < 10 and abs(ecg["at"][-10]) < 5   # lined up with the real night
    assert out["summary"]["ecg_sleep"]["participants"] == 2
