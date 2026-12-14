"""experiments/results_table.py on a small run folder: single models, ensembles (newest file wins) and combinations."""
from __future__ import annotations

import contextlib
import io
import json
import os

import results_table as rt

CLASSES = ["W", "Light", "Deep", "REM"]


def seed_result(run, arm, seed, kappa, f1):
    folder = run / arm / f"seed{seed}"
    folder.mkdir(parents=True)
    pooled = dict(kappa=kappa, macro_f1=sum(f1) / len(f1), f1=f1, confusion=[[1, 0, 0, 0]] * 4)
    (folder / "results.json").write_text(json.dumps(dict(seed=seed, classes=CLASSES, pooled=pooled)))


def scores(kappa, f1):
    return dict(accuracy=0.6, kappa=kappa, macro_f1=sum(f1) / len(f1), f1=f1)


def test_table_and_what_is_missing(tmp_path):
    run = tmp_path / "mambasleepnet_cw-sqrt_sel-kappa"
    for arm, base in (("real", 0.2), ("real_acc", 0.28), ("cal", 0.29), ("new", 0.25)):
        for s in (0, 1, 2):
            seed_result(run, arm, s, base + 0.01 * s, [0.4, 0.7, 0.1 + 0.01 * s, 0.3])
    seed_result(run, "half", 0, 0.1, [0.1, 0.1, 0.1, 0.1])
    old = run / "ensemble_cal_real_acc+cal.json"
    old.write_text(json.dumps(dict(classes=CLASSES, results=[
        dict(arm="cal", seeds=[0, 1, 2], rows={"ensemble": scores(0.30, [0.5] * 4), "ensemble + bias": scores(0.31, [0.5] * 4)}),
        dict(arm="real_acc+cal", arms=["real_acc", "cal"], seeds={"real_acc": [0, 1, 2], "cal": [0, 1, 2]},
             rows={"ensemble": scores(0.39, [0.6] * 4), "ensemble + bias": scores(0.37, [0.6] * 4)})])))
    new = run / "ensemble_cal_real.json"
    new.write_text(json.dumps(dict(classes=CLASSES, results=[
        dict(arm="cal", seeds=[0, 1, 2], rows={"ensemble": scores(0.336, [0.5] * 4)}),
        dict(arm="real", seeds=[0, 1, 2], rows={"ensemble": scores(0.276, [0.4] * 4)})])))
    os.utime(old, (1, 1))                                             # the second file is the newer one

    out_text = io.StringIO()
    with contextlib.redirect_stdout(out_text):
        out = rt.main([str(run), "--csv", str(tmp_path / "t.csv")])
    text = out_text.getvalue()
    assert abs(out["singles"]["cal"][0]["kappa"] - 0.30) < 1e-9 and out["singles"]["cal"][0]["f1"][2] == 0.11
    assert out["ensembles"]["cal"][0]["kappa"] == 0.336               # from the newest file
    assert out["combinations"]["real_acc+cal"][0]["kappa"] == 0.39
    assert out["no_ensemble"] == ["real_acc", "new"] and out["no_combination"] == ["real", "new"]
    assert "fewer than 3 seeds: half (1)" in text
    assert "--arms real_acc new" in text and "--combine real_acc+real real_acc+new" in text
    assert text.index("| real |") < text.index("| real_acc |") < text.index("| cal |")
    assert "| real_acc+cal | 3 | 0.390 |" in text
    assert (tmp_path / "t.csv").read_text().count("\n") == 1 + 5 + 2 + 1

    with contextlib.redirect_stdout(io.StringIO()):
        biased = rt.main([str(run), "--bias", "--arms", "cal"])
    assert biased["ensembles"]["cal"][0]["kappa"] == 0.31             # only the old file has + bias rows
    assert set(biased["singles"]) == {"cal"} and set(biased["combinations"]) == {"real_acc+cal"}
