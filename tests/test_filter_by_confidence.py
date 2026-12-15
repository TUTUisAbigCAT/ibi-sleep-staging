"""experiments/filter_by_confidence.py with a stand-in scorer: scores, the summary, and the filtered arm."""
from __future__ import annotations

import contextlib
import io
import json

import numpy as np
import pytest

import filter_by_confidence as fc
import run_folds as rf

EPOCH = 750


def night(path, stages, rng, dtype=np.int64, **extra):
    data = 0.9 + 0.05 * rng.standard_normal(len(stages) * EPOCH)
    np.savez_compressed(path, data=data.reshape(-1, 1).astype(np.float32),
                        stages=np.repeat(np.asarray(stages), EPOCH).astype(dtype), fs=np.array(25),
                        epoch_index=np.arange(len(stages)), **extra)


def fake_predictor(args, folds, index):
    """Every third epoch sure and right, the next right but unsure, the next sure and wrong."""
    def predict(folder, sids):
        out = {}
        for s in sids:
            with np.load(folder / f"{s}.npz") as z:
                labels = fc.epoch_labels(z["stages"], z["stages"].size // EPOCH)
            probs = np.full((labels.size, 4), 0.01)
            for e, y in enumerate(labels):
                if e % 3 == 0:
                    probs[e, y] = 0.97
                elif e % 3 == 1:
                    probs[e] = 0.2
                    probs[e, y] = 0.4
                else:
                    probs[e, (y + 1) % 4] = 0.97
            out[s] = (labels, probs / probs.sum(1, keepdims=True))
        return out
    return predict


def build(tmp_path, rng):
    folds = [dict(fold=0, train=["S001", "S002"], val=["S003"], test=["S004"]),
             dict(fold=1, train=["S003", "S004"], val=["S001"], test=["S002"])]
    (tmp_path / "folds.json").write_text(json.dumps(dict(folds=folds)))
    real = tmp_path / "real"
    real.mkdir()
    hyp = {s: rng.choice([0, 2, 3, 4], 30) for s in ("S001", "S002", "S003", "S004")}
    for s, h in hyp.items():
        night(real / f"{s}.npz", h, rng)
    for f in folds:
        d = tmp_path / "sets_aug" / "aug_night_x" / f"fold{f['fold']}"
        d.mkdir(parents=True)
        for s in f["val"] + f["test"]:
            (d / f"{s}.npz").symlink_to(real / f"{s}.npz")
        for s in f["train"]:
            (d / f"{s}.npz").symlink_to(real / f"{s}.npz")
            night(d / f"{s}__copy.npz", hyp[s][::-1], rng, dtype=np.uint8, donor=np.array("S009"))
        (d / "manifest.json").write_text(json.dumps(dict(arm="aug_night_x")))
    return folds


def test_score_then_filter(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    folds = build(tmp_path, rng)
    monkeypatch.setattr(fc, "make_predictor", fake_predictor)
    sets, scores = tmp_path / "sets_aug", tmp_path / "scores" / "x_by_real"
    common = ["--folds", str(tmp_path / "folds.json"), "--sets", str(sets), "--arm", "aug_night_x"]
    with contextlib.redirect_stdout(io.StringIO()):
        out = fc.main(["score", "--model", "mambasleepnet", *common, "--results", str(tmp_path),
                       "--output", str(scores)])
    assert sorted(p.name for p in (scores / "fold0").iterdir()) == ["S001__copy.npz", "S002__copy.npz"]
    deep = out["generated"]["Deep"]
    assert deep["epochs"] > 0 and abs(deep["correct"] - 2 / 3) < 0.2
    assert deep["kept"]["0.5"] < deep["kept"]["1"] <= deep["correct"] + 1e-9
    assert out["real_validation"]["W"]["epochs"] > 0
    with pytest.raises(SystemExit, match="never overwritten"):
        fc.main(["score", "--model", "mambasleepnet", *common, "--results", str(tmp_path), "--output", str(scores)])

    with contextlib.redirect_stdout(io.StringIO()):
        report = fc.main(["filter", *common, "--scores", str(scores), "--max-entropy", "0.5", "--stages", "Deep",
                          "--suffix", "filt05"])
    new = sets / "aug_night_x_filt05" / "fold0"
    assert (new / "S003.npz").is_symlink() and (new / "S001.npz").is_symlink()
    assert (new / "source_manifest.json").is_file() and (sets / "aug_night_x_filt05" / "filter.json").is_file()
    with np.load(sets / "aug_night_x" / "fold0" / "S001__copy.npz") as z:
        before = fc.epoch_labels(z["stages"], 30)
    with np.load(new / "S001__copy.npz", allow_pickle=True) as z:
        after = fc.epoch_labels(z["stages"], 30)
        assert str(z["donor"]) == "S009" and z["stages"].dtype == np.int16
        assert "confidence_filter" in z.files
    e = np.arange(30)
    dropped = (before == 2) & (e % 3 != 0)
    assert (after[dropped] == -1).all() and np.array_equal(after[~dropped], before[~dropped])
    assert report["fold0"]["W"]["kept"] == report["fold0"]["W"]["epochs"]          # only Deep filtered
    assert rf.training_ids(new, folds[0]) == ["S001", "S002", "S001__copy", "S002__copy"]

    (scores / "fold1" / "S003__copy.npz").unlink()                    # checked before anything is written
    with pytest.raises(SystemExit, match="no scores"):
        fc.main(["filter", *common, "--scores", str(scores), "--max-entropy", "1", "--suffix", "all"])
    assert not (sets / "aug_night_x_all").exists()


def test_entropy_bounds():
    h = fc.entropy(np.array([[1.0, 0, 0, 0], [0.25] * 4, [0.97, 0.01, 0.01, 0.01]]))
    assert h[0] < 1e-6 and abs(h[1] - 1) < 1e-9 and 0.1 < h[2] < 0.15
