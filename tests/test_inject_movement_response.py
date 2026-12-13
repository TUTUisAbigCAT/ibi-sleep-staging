"""Movement-response injection (experiments/inject_movement_response.py) on the synthetic nights of the
movement diagnostic: the real dip moves into the generated nights at the ACC onsets, nothing else changes."""
from __future__ import annotations

import contextlib
import io
import json

import numpy as np

import acc_inputs
import inject_movement_response as imr
from test_movement_hr_response import BURSTS, DIP_S, START, write_files

SIDS = ("S001", "S002", "S003", "S004")


def run(tmp_path, *extra):
    with contextlib.redirect_stdout(io.StringIO()):
        return imr.main(["--folds", str(tmp_path / "folds.json"), "--real", str(tmp_path / "real"),
                         "--acc", str(tmp_path / "acc"), "--generated", str(tmp_path / "gen_fold{fold}"),
                         "--output", str(tmp_path / "out" / "fold{fold}"), *extra])


def test_template_from_training_participants_added_at_onsets(tmp_path):
    rng = np.random.default_rng(2)
    for sid in SIDS:
        write_files(tmp_path, sid, rng)
    with np.load(tmp_path / "real" / "S004.npz") as z:                # a test participant's heart: twice the dip
        night = {k: z[k] for k in z.files}
    data = night["data"].reshape(-1, 25)
    for t in BURSTS:
        data[t:t + 10] -= DIP_S
    np.savez_compressed(tmp_path / "real" / "S004.npz", **dict(night, data=data.reshape(-1, 1)))
    (tmp_path / "folds.json").write_text(json.dumps(dict(folds=[dict(fold=1, train=["S001", "S002"], val=["S003"],
                                                                     test=["S004"])])))
    acc_inputs._CACHE.clear()
    report = run(tmp_path)[1]
    assert report["template_from_participants"] == 2 and report["nights"] == 4 and report["onsets"] == 20
    template = np.array(report["template_ms"])
    assert template.size == 30 and -90 < template[:9].min() < -70        # the training participants' 80 ms only
    assert abs(template[12:24]).max() < 10 and template[-1] == 0         # back to 0 (noise), tapered
    assert abs(report["check"]["before"]["peak_ms"]) < 10
    assert -90 < report["check"]["after"]["peak_ms"] < -70

    with np.load(tmp_path / "gen_fold1" / "S001.npz") as g, np.load(tmp_path / "out" / "fold1" / "S001.npz") as o:
        assert set(o.files) == set(g.files) | {"movement_onsets_s", "movement_template_ms"}
        np.testing.assert_array_equal(o["movement_onsets_s"], BURSTS)
        diff = (o["data"] - g["data"]).reshape(-1, 25).mean(axis=1) * 1000      # per second, ms
        expected = np.zeros_like(diff)
        stored = o["movement_template_ms"]
        np.testing.assert_allclose(stored, template, atol=0.006)          # the report rounds to 0.01 ms
        for t in BURSTS:
            expected[t:t + 30] = stored
        np.testing.assert_allclose(diff, expected, atol=1e-3)
        for key in ("stages", "epoch_index"):
            np.testing.assert_array_equal(o[key], g[key])
    before = (tmp_path / "out" / "fold1" / "S001.npz").stat().st_mtime_ns
    again = run(tmp_path)[1]                                            # kept, not written twice
    assert again["kept"] == 4 and (tmp_path / "out" / "fold1" / "S001.npz").stat().st_mtime_ns == before
    assert again["check"]["after"]["peak_ms"] == report["check"]["after"]["peak_ms"]
