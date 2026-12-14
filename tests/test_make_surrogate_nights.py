"""Non-generative controls (experiments/make_surrogate_nights.py): beats shuffled inside each window, or a
same-stage window of another training participant calibrated to the window's mean and SD."""
from __future__ import annotations

import contextlib
import io
import json

import numpy as np
import pytest

import make_replacement_sets as mrs
import make_surrogate_nights as msn

EPOCH = 750
TRAIN, VAL, TEST = ["S001", "S002", "S003"], ["S004"], ["S005"]


def step_window(rng, level):
    """A 30-s window of 25 Hz IBI as a step signal: 0 before the first and after the last beat."""
    out = np.zeros(EPOCH)
    position = int(rng.integers(5, 20))
    while True:
        ibi = max(0.4, level + rng.normal(0, 0.06))
        length = int(round(ibi * 25))
        if position + length > EPOCH - int(rng.integers(5, 20)):
            break
        out[position:position + length] = round(ibi, 4)
        position += length
    return out


def write_nights(folder, rng):
    folder.mkdir()
    for p, sid in enumerate(TRAIN + VAL + TEST):
        n = 40
        stages = rng.choice([0, 1, 2, 3, 4], n)
        windows = np.stack([step_window(rng, 0.8 + 0.05 * p + 0.02 * s) for s in stages])
        windows[5, 300:400] = 0                                        # a gap inside one window
        windows[7, :] = 0                                              # a window without beats
        np.savez_compressed(folder / f"{sid}.npz", data=windows.reshape(-1, 1).astype(np.float32),
                            stages=np.repeat(stages, EPOCH), fs=np.array(25), ahi=np.array(3.0),
                            epoch_index=np.arange(n) + 10)


def run(tmp_path, mode, *extra):
    with contextlib.redirect_stdout(io.StringIO()):
        return msn.main(["--folds", str(tmp_path / "folds.json"), "--real", str(tmp_path / "real"), "--mode", mode,
                         "--output-dir", str(tmp_path / mode / "fold{fold}"), *extra])


@pytest.fixture
def setup(tmp_path):
    write_nights(tmp_path / "real", np.random.default_rng(0))
    (tmp_path / "folds.json").write_text(json.dumps(dict(folds=[dict(fold=1, train=TRAIN, val=VAL, test=TEST)])))
    return tmp_path


def load(path):
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def test_shuffle_keeps_each_windows_samples_and_moves_the_beats(setup):
    run(setup, "shuffle")
    out_dir = setup / "shuffle" / "fold1"
    assert sorted(p.name for p in out_dir.glob("*.npz")) == [f"{s}.npz" for s in TRAIN]   # training only
    moved = 0
    for sid in TRAIN:
        real, sur = load(setup / "real" / f"{sid}.npz"), load(out_dir / f"{sid}.npz")
        for key in ("stages", "epoch_index", "fs", "ahi"):
            np.testing.assert_array_equal(sur[key], real[key])
        r, s = real["data"].reshape(-1, EPOCH), sur["data"].reshape(-1, EPOCH)
        np.testing.assert_array_equal(np.sort(s, axis=1), np.sort(r, axis=1))   # the same samples per window
        np.testing.assert_array_equal(s > 0, r > 0)                             # gaps and edges in place
        for w_r, w_s in zip(r, s):
            beats_r, beats_s = msn.runs(w_r), msn.runs(w_s)
            if len(beats_r) >= 4:
                assert w_s[beats_r[1][0]] == w_r[beats_r[1][0]]                # the first (cut) beat stays
                assert w_s[beats_r[-2][1] - 1] == w_r[beats_r[-2][1] - 1]      # and the last
            moved += not np.array_equal(w_r, w_s)
    assert moved > 0.8 * 3 * 40
    again = setup / "again"                                                    # the same seed, the same nights
    with contextlib.redirect_stdout(io.StringIO()):
        msn.main(["--folds", str(setup / "folds.json"), "--real", str(setup / "real"), "--mode", "shuffle",
                  "--output-dir", str(again / "fold{fold}")])
    np.testing.assert_array_equal(load(again / "fold1" / "S001.npz")["data"], load(out_dir / "S001.npz")["data"])
    with pytest.raises(SystemExit):                                            # never overwritten
        run(setup, "shuffle")


def zscore(window):
    v = window[window > 0].astype(np.float64)
    return (v - v.mean()) / v.std() if v.size > 1 and v.std() > 0 else None


def find_donor(shapes, window):
    z = zscore(window)
    hits = [(sid, stage) for other, sid, stage in shapes.get(z.size, []) if np.allclose(other, z, atol=1e-3)]
    return hits[0] if len(hits) == 1 else None


def test_swap_takes_same_stage_windows_of_other_training_participants(setup):
    run(setup, "swap")
    out_dir = setup / "swap" / "fold1"
    shapes = {}                                                    # number of beats -> [(z-scored detail, sid, stage)]
    for sid in TRAIN + VAL + TEST:
        real = load(setup / "real" / f"{sid}.npz")
        for w, stage in zip(real["data"].reshape(-1, EPOCH), real["stages"][::EPOCH]):
            z = zscore(w)
            if z is not None:
                shapes.setdefault(z.size, []).append((z, sid, int(stage)))
    swapped = 0
    for sid in TRAIN:
        real, sur = load(setup / "real" / f"{sid}.npz"), load(out_dir / f"{sid}.npz")
        np.testing.assert_array_equal(sur["stages"], real["stages"])
        for w_r, w_s, stage in zip(real["data"].reshape(-1, EPOCH), sur["data"].reshape(-1, EPOCH),
                                   real["stages"][::EPOCH]):
            if (w_r > 0).sum() < 125:                                          # too few beats: stays real
                np.testing.assert_array_equal(w_s, w_r)
                continue
            donor = find_donor(shapes, w_s)
            assert donor is not None and donor[0] in TRAIN and donor[0] != sid and donor[1] == int(stage)
            r, s = w_r[w_r > 0], w_s[w_s > 0]
            assert abs(s.mean() - r.mean()) < 1e-4                            # calibrated to the window
            assert abs(s.std() - r.std()) < 1e-4                              # (no scale reaches the clip here)
            swapped += 1
    assert swapped > 0.8 * 3 * 38
    report = json.loads((out_dir / "surrogate.json").read_text())
    assert report["options"]["mode"] == "swap" and set(report["nights"]) == set(TRAIN)


def test_surrogates_build_an_aug_arm(setup):
    run(setup, "swap")
    with contextlib.redirect_stdout(io.StringIO()):
        mrs.main(["--folds", str(setup / "folds.json"), "--real", str(setup / "real"),
                  "--generated", str(setup / "swap" / "fold{fold}"), "--output-dir", str(setup / "sets"),
                  "--arms", "aug:gen:all", "--suffix", "swap"])
    folder = setup / "sets" / "aug_gen_all_swap" / "fold1"
    assert sorted(p.name for p in folder.glob("*__copy.npz")) == [f"{s}__copy.npz" for s in TRAIN]
