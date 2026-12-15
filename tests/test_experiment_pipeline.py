"""Folds -> replacement sets -> run_folds with WatchSleepNet and MambaSleepNet (tiny models, CPU)."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from test_make_replacement_sets import night

TINY = dict(watchsleepnet=dict(num_channels=8, hidden_dim=8, num_heads=2, num_layers=1, tcn_layers=1, kernel_size=3),
            mambasleepnet=dict(hidden_dim=16, num_mamba_layers=1, d_state=4))


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    import make_folds
    import make_replacement_sets

    folder = tmp_path_factory.mktemp("experiment")
    rng = np.random.default_rng(0)
    real, gen = folder / "real", folder / "gen"
    real.mkdir(); gen.mkdir()
    for k in range(12):
        sid = f"S{k + 1:03d}"
        stages = rng.choice([0, 1, 2, 4], 20 + k)
        if k % 3 == 0:
            stages[3:15] = 3                                          # a third with deep sleep
        arrays = night(stages, 0.0, rng)
        arrays["ahi"] = np.array(float(5 * k))
        np.savez_compressed(real / f"{sid}.npz", **arrays)
        np.savez_compressed(gen / f"{sid}.npz", **dict(night(stages, 0.05, rng), ahi=np.array(float(5 * k))))
    with contextlib.redirect_stdout(io.StringIO()):
        summary = make_folds.main(["--nights", str(real), "--output", str(folder / "folds.json"), "--folds", "2",
                                   "--val-fraction", "0.2"])
        make_replacement_sets.main(["--folds", str(folder / "folds.json"), "--real", str(real),
                                    "--generated", str(gen), "--output-dir", str(folder / "sets"),
                                    "--arms", "real", "gen:Deep,REM"])
    return folder, summary


def test_folds(experiment):
    folder, summary = experiment
    tests = sorted(s for f in summary["folds"] for s in f["test"])
    assert tests == [f"S{k:03d}" for k in range(1, 13)]
    for f in summary["folds"]:
        assert not set(f["test"]) & set(f["generator_train"])
        assert sorted(f["train"] + f["val"]) == f["generator_train"]
        assert f["val"]
        assert sum(summary["participants"][s]["deep_epochs"] >= 10 for s in f["test"]) == 2
    with pytest.raises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
        import make_folds
        make_folds.main(["--nights", str(folder / "real"), "--output", str(folder / "folds.json")])


@pytest.mark.parametrize("model", ["watchsleepnet", "mambasleepnet"])
def test_run_folds(experiment, model):
    import run_folds

    folder, _ = experiment
    common = ["--model", model, "--folds", str(folder / "folds.json"), "--sets", str(folder / "sets"),
              "--output-dir", str(folder / "results"), "--num-workers", "0", "--device", "cpu", "--batch-size", "2",
              "--model-params", json.dumps(TINY[model])]
    with contextlib.redirect_stdout(io.StringIO()):
        check = run_folds.main(common + ["--check"])
        summary = run_folds.main(common + ["--seeds", "0", "--epochs", "2", "--patience", "1", "--quiet"])
    assert check["classes"] == ["W", "Light", "Deep", "REM"]
    assert sorted(summary) == ["gen_Deep-REM", "real"]
    assert "diff_vs_real_mean" in summary["gen_Deep-REM"]["kappa"]
    result = json.loads((folder / "results" / model / "real" / "seed0" / "results.json").read_text())
    assert result["model"] == model
    total = sum(20 + k for k in range(12))
    assert result["pooled"]["epochs"] == total                         # every test epoch of both folds
    assert len(result["pooled"]["f1"]) == 4
    assert all(f["checkpoint_found"] for f in result["per_fold"])
    assert (folder / "results" / model / "summary.csv").is_file()


def test_class_weights_formula():
    import run_folds

    labels = [0] * 20 + [1] * 64 + [2] * 4 + [3] * 12 + [-1] * 7            # -1 (unscored) is ignored
    weights, counts = run_folds.class_weights(labels, 4, "sqrt")
    assert counts.tolist() == [20, 64, 4, 12]
    share = counts / counts.sum()
    assert np.isclose(np.sum(share * weights), 1.0)                          # mean weight over the epochs is 1
    assert np.allclose(weights / weights[1], np.sqrt(share[1] / share))     # ~ share^-1/2
    assert weights[2] / weights[1] == pytest.approx(4.0)                     # Deep 4 %, Light 64 %
    inverse, _ = run_folds.class_weights(labels, 4, "inverse")
    assert np.allclose(inverse * share, inverse[0] * share[0])               # ~ share^-1: equal total per class
    missing, _ = run_folds.class_weights([0, 0, 1, 3], 4, "sqrt")
    assert missing[2] == 0 and np.all(np.isfinite(missing))                  # a class absent from training


def test_engine_uses_each_folds_loss(experiment):
    import torch
    import run_folds

    folder, _ = experiment
    modules = run_folds.import_modeling()
    config, data_setup, engine = modules
    folds = json.loads((folder / "folds.json").read_text())["folds"]
    loaders = [tuple(run_folds.loader(data_setup, folder / "sets" / "real" / f"fold{f['fold']}", f[part], 2, False, 0)
                     for part in ("train", "val", "test")) for f in folds]

    class Counting(torch.nn.CrossEntropyLoss):
        def __init__(self):
            super().__init__(ignore_index=-1)
            self.calls = 0

        def forward(self, *a):
            self.calls += 1
            return super().forward(*a)

    losses = [Counting() for _ in folds]
    params = dict(config.WatchSleepNetConfig.to_dict(), **TINY["watchsleepnet"])
    with contextlib.redirect_stdout(io.StringIO()):
        engine.train_cross_validate(model_name="watchsleepnet", model_params=params, dataloader_folds=loaders,
                                    saved_model_path=None, learning_rate=1e-3, weight_decay=0.0, loss_fn=losses,
                                    num_epochs=1, patience=1, device=torch.device("cpu"),
                                    checkpoint_path=str(folder / "engine_check.pt"), freeze_layers=False)
    assert all(loss.calls > 0 for loss in losses)


def test_run_folds_with_class_weights(experiment):
    import run_folds

    folder, _ = experiment
    out = folder / "results_weighted"
    common = ["--model", "mambasleepnet", "--folds", str(folder / "folds.json"), "--sets", str(folder / "sets"),
              "--output-dir", str(out), "--num-workers", "0", "--device", "cpu", "--batch-size", "2",
              "--model-params", json.dumps(TINY["mambasleepnet"]), "--seeds", "0", "--epochs", "2",
              "--patience", "1", "--quiet", "--arms", "real"]
    with contextlib.redirect_stdout(io.StringIO()):
        summary = run_folds.main(common + ["--class-weights", "sqrt"])
    assert sorted(summary) == ["real"]
    assert not (out / "mambasleepnet").exists()                              # weighted runs never mix in
    result = json.loads((out / "mambasleepnet_cw-sqrt" / "real" / "seed0" / "results.json").read_text())
    weighting = result["settings"]["class_weights"]
    assert weighting["scheme"] == "sqrt" and len(weighting["folds"]) == 2
    folds = json.loads((folder / "folds.json").read_text())["folds"]
    for fold, w in zip(folds, weighting["folds"]):
        expected = 0
        for sid in fold["train"]:
            stages = np.load(folder / "sets" / "real" / f"fold{fold['fold']}" / f"{sid}.npz")["stages"][::750]
            expected += len(stages)
        assert sum(w["training_epochs"]) == expected                         # every training epoch counted
        share = np.array(w["training_epochs"]) / expected
        assert np.isclose(np.sum(share * np.array(w["weights"])), 1.0, atol=1e-3)
    assert (out / "mambasleepnet_cw-sqrt" / "summary.csv").is_file()


def test_checkpoint_rules():
    """kappa-and-loss keeps a checkpoint only when both improve; kappa follows validation kappa alone."""
    import torch
    import run_folds

    modules = run_folds.import_modeling()
    engine = modules[2]
    history = [(0.0, 1.00), (0.10, 1.05), (0.25, 1.10), (0.20, 1.20), (0.18, 1.30), (0.15, 1.40)]
    kept = {}
    for select, (metrics, modes) in run_folds.SELECTION.items():
        model = torch.nn.Linear(1, 1)
        path = Path(run_folds.__file__).parent / f"_rule_{select}.pt"
        stop = engine.EarlyStoppingAndCheckpoint(patience=3, verbose=False, checkpoint_path=str(path),
                                                 monitor=metrics, monitor_modes=modes, save_every=10 ** 6)
        try:
            for epoch, (kappa, loss) in enumerate(history):
                with torch.no_grad():
                    model.weight.fill_(epoch)                               # the weight records the epoch
                stop({"val_kappa": kappa, "val_loss": loss}, model, epoch)
                if stop.early_stop:
                    break
            kept[select] = (int(torch.load(path)["weight"].item()), epoch)
        finally:
            path.unlink(missing_ok=True)
    assert kept["kappa-and-loss"] == (0, 3)        # first epoch kept, stopped after 3 without a joint improvement
    assert kept["kappa"] == (2, 5)                 # best validation kappa kept


def test_run_folds_select_kappa(experiment, monkeypatch):
    import run_folds

    folder, _ = experiment
    out = folder / "results_select"
    seen = []
    engine = run_folds.import_modeling()[2]
    original = engine.train_cross_validate

    def spy(**kwargs):
        seen.append((kwargs["monitor_metrics"], kwargs["monitor_modes"]))
        return original(**kwargs)

    monkeypatch.setattr(engine, "train_cross_validate", spy)
    common = ["--model", "mambasleepnet", "--folds", str(folder / "folds.json"), "--sets", str(folder / "sets"),
              "--output-dir", str(out), "--num-workers", "0", "--device", "cpu", "--batch-size", "2",
              "--model-params", json.dumps(TINY["mambasleepnet"]), "--seeds", "0", "--epochs", "2",
              "--patience", "1", "--quiet", "--arms", "real", "--class-weights", "sqrt"]
    with contextlib.redirect_stdout(io.StringIO()):
        run_folds.main(common + ["--select", "kappa"])
        run_folds.main(common)
    assert seen == [(("val_kappa",), ("max",)), (("val_kappa", "val_loss"), ("max", "min"))]
    result = json.loads((out / "mambasleepnet_cw-sqrt_sel-kappa" / "real" / "seed0" / "results.json").read_text())
    assert result["settings"]["selection"] == "kappa"
    default = json.loads((out / "mambasleepnet_cw-sqrt" / "real" / "seed0" / "results.json").read_text())
    assert default["settings"]["selection"] == "kappa-and-loss"              # the two rules never mix


def test_run_folds_trains_on_augmented_copies(experiment):
    import make_replacement_sets
    import run_folds

    folder, _ = experiment
    real = folder / "real"
    with contextlib.redirect_stdout(io.StringIO()):
        make_replacement_sets.main(["--folds", str(folder / "folds.json"), "--real", str(real),
                                    "--generated", str(folder / "gen"), "--output-dir", str(folder / "sets_aug"),
                                    "--arms", "aug:gen:Deep,REM"])
    folds = json.loads((folder / "folds.json").read_text())["folds"]
    arm = folder / "sets_aug" / "aug_gen_Deep-REM"
    for f in folds:
        ids = run_folds.training_ids(arm / f"fold{f['fold']}", f)
        assert ids == f["train"] + [f"{s}__copy" for s in f["train"]]
        assert run_folds.training_ids(folder / "sets" / "real" / f"fold{f['fold']}", f) == f["train"]
    out = folder / "results_aug"
    common = ["--model", "mambasleepnet", "--folds", str(folder / "folds.json"), "--sets", str(folder / "sets_aug"),
              "--output-dir", str(out), "--num-workers", "0", "--device", "cpu", "--batch-size", "2",
              "--model-params", json.dumps(TINY["mambasleepnet"]), "--seeds", "0", "--epochs", "1",
              "--patience", "1", "--quiet", "--select", "kappa"]
    with contextlib.redirect_stdout(io.StringIO()):
        run_folds.main(common)
    result = json.loads((out / "mambasleepnet_sel-kappa" / "aug_gen_Deep-REM" / "seed0" / "results.json").read_text())
    assert [p["training_nights"] for p in result["per_fold"]] == [2 * len(f["train"]) for f in folds]


def test_bias_tuning_lifts_an_underpredicted_class():
    import ensemble_eval

    rng = np.random.default_rng(0)
    true = rng.integers(0, 3, 600)
    logits = np.eye(3)[true] * 1.0 + rng.normal(0, 0.6, (600, 3))
    logits[:, 2] -= 1.2                                                   # class 2 almost never predicted
    logp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    import run_folds
    before = run_folds.scores(true, logp.argmax(1), 3)["macro_f1"]
    bias, after = ensemble_eval.tune_bias(true, logp, 3, "macro_f1")
    assert bias[0] == 0 and bias[2] > 0.5
    assert after > before + 0.05


def test_ensemble_eval_matches_single_runs(experiment):
    import ensemble_eval
    import run_folds

    folder, _ = experiment
    out = folder / "results_ens"
    common = ["--model", "mambasleepnet", "--folds", str(folder / "folds.json"), "--sets", str(folder / "sets"),
              "--output-dir", str(out), "--num-workers", "0", "--device", "cpu", "--batch-size", "2",
              "--model-params", json.dumps(TINY["mambasleepnet"]), "--seeds", "0", "1", "--epochs", "1",
              "--patience", "1", "--quiet", "--arms", "real", "--select", "kappa"]
    with contextlib.redirect_stdout(io.StringIO()):
        run_folds.main(common)
        results = ensemble_eval.main(["--model", "mambasleepnet", "--folds", str(folder / "folds.json"),
                                      "--sets", str(folder / "sets"), "--results", str(out / "mambasleepnet_sel-kappa"),
                                      "--arms", "real", "missing_arm", "--seeds", "0", "1", "--device", "cpu"])
    assert [r["arm"] for r in results] == ["real"]                          # an arm without checkpoints is skipped
    rows = results[0]["rows"]
    assert list(rows) == ["seed 0", "seed 1", "seed mean", "ensemble", "seed 0 + bias", "seed 1 + bias",
                          "seed mean + bias", "ensemble + bias"]
    for seed in (0, 1):
        single = json.loads((out / "mambasleepnet_sel-kappa" / "real" / f"seed{seed}" / "results.json").read_text())
        assert abs(rows[f"seed {seed}"]["kappa"] - single["pooled"]["kappa"]) < 1e-9       # same as the run itself
        assert rows[f"seed {seed}"]["confusion"] == single["pooled"]["confusion"]
    assert (out / "mambasleepnet_sel-kappa" / "ensemble_real_missing_arm.json").is_file()


def test_weighted_loss_matches_cross_entropy_and_drops_zero_weight_nights():
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modeling"))
    import engine

    torch.manual_seed(0)
    outputs, labels = torch.randn(12, 4), torch.tensor([0, 1, 2, 3, -1, 1, 1, 0, 2, 3, 3, -1])
    loss = torch.nn.CrossEntropyLoss(weight=torch.tensor([0.5, 1.0, 2.0, 1.5]), ignore_index=-1)
    same = engine.weighted_loss(loss, outputs, labels, torch.ones(12))
    assert torch.allclose(same, loss(outputs, labels))
    keep = torch.tensor([1.0] * 6 + [0.0] * 6)                      # the second night counts nothing
    assert torch.allclose(engine.weighted_loss(loss, outputs, labels, keep), loss(outputs[:6], labels[:6]))
    half = engine.weighted_loss(loss, outputs, labels, torch.tensor([1.0] * 6 + [0.5] * 6))
    lo, hi = sorted([loss(outputs[:6], labels[:6]).item(), loss(outputs[6:], labels[6:]).item()])
    assert lo - 1e-6 <= half.item() <= hi + 1e-6


def test_run_folds_generated_weight_and_finetune(experiment):
    import make_replacement_sets
    import run_folds

    folder, _ = experiment
    sets = folder / "sets_aug_w"
    with contextlib.redirect_stdout(io.StringIO()):
        make_replacement_sets.main(["--folds", str(folder / "folds.json"), "--real", str(folder / "real"),
                                    "--generated", str(folder / "gen"), "--output-dir", str(sets),
                                    "--arms", "aug:gen:all", "real"])
    folds = json.loads((folder / "folds.json").read_text())["folds"]
    arm = sets / "aug_gen_all" / "fold0"
    ids = run_folds.training_ids(arm, folds[0])
    _, data_setup, _ = run_folds.import_modeling()
    batch = next(iter(run_folds.loader(data_setup, arm, ids, len(ids), False, 0, 0.25)))
    assert len(batch) == 5
    assert sorted(batch[4].tolist()) == sorted([1.0] * len(folds[0]["train"]) + [0.25] * len(folds[0]["train"]))
    out = folder / "results_w"
    common = ["--model", "mambasleepnet", "--folds", str(folder / "folds.json"), "--sets", str(sets),
              "--output-dir", str(out), "--num-workers", "0", "--device", "cpu", "--batch-size", "2",
              "--model-params", json.dumps(TINY["mambasleepnet"]), "--seeds", "0", "--epochs", "1",
              "--patience", "1", "--quiet", "--select", "kappa"]
    with contextlib.redirect_stdout(io.StringIO()):
        run_folds.main(common + ["--arms", "real"])
        run_folds.main(common + ["--arms", "aug_gen_all", "--generated-weight", "0.5"])
        summary = run_folds.main(common + ["--arms", "aug_gen_all", "--finetune-real"])
    run = out / "mambasleepnet_sel-kappa"
    weighted = json.loads((run / "aug_gen_all_gw0.5" / "seed0" / "results.json").read_text())
    assert weighted["arm"] == "aug_gen_all_gw0.5" and weighted["data_arm"] == "aug_gen_all"
    assert weighted["settings"]["generated_weight"] == 0.5
    tuned = json.loads((run / "aug_gen_all_ft" / "seed0" / "results.json").read_text())
    for row in tuned["per_fold"]:
        assert row["finetune"]["kept"] in ("first", "finetuned")
        assert row["finetune"]["val_kappa_first"] is not None
    assert {"real", "aug_gen_all_gw0.5", "aug_gen_all_ft"} <= set(summary)
    assert "diff_vs_real_mean" in summary["aug_gen_all_ft"]["kappa"]
    with pytest.raises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
        run_folds.main(common + ["--arms", "aug_gen_all", "--generated-weight", "-1"])



def test_engine_resumes_at_first_unfinished_fold(experiment):
    """A run stopped during fold 2 and started again keeps fold 1 and trains fold 2 exactly as without the stop."""
    import shutil
    import torch
    import run_folds

    folder, _ = experiment
    config, data_setup, engine = run_folds.import_modeling()
    folds = json.loads((folder / "folds.json").read_text())["folds"]
    loaders = [tuple(run_folds.loader(data_setup, folder / "sets" / "real" / f"fold{f['fold']}", f[part], 2,
                                      part == "train", 0) for part in ("train", "val", "test")) for f in folds]
    params = dict(config.WatchSleepNetConfig.to_dict(), **TINY["watchsleepnet"])

    def train(out):
        out.mkdir(exist_ok=True)
        run_folds.set_seed(0)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            engine.train_cross_validate(model_name="watchsleepnet", model_params=params, dataloader_folds=loaders,
                                        learning_rate=1e-3, weight_decay=0.0, num_epochs=2, patience=2,
                                        loss_fn=torch.nn.CrossEntropyLoss(ignore_index=-1),
                                        device=torch.device("cpu"), checkpoint_path=str(out / "m.pt"),
                                        monitor_metrics=("val_kappa",), monitor_modes=("max",), resume=True)
        return log.getvalue()

    whole, stopped = folder / "resume_whole", folder / "resume_stopped"
    assert "trained before" not in train(whole)
    assert sorted(p.name for p in whole.glob("*.done")) == ["m_fold1.pt.done", "m_fold2.pt.done"]
    stopped.mkdir()
    for name in ("m_fold1.pt", "m_fold1.pt.done"):
        shutil.copy(whole / name, stopped / name)
    shutil.copy(whole / "m_fold1.pt", stopped / "m_fold2.pt")            # fold 2 stopped half way: no .done
    fold1 = (stopped / "m_fold1.pt").read_bytes()
    log = train(stopped)
    assert "Fold 1 trained before" in log and "Fold 2 trained before" not in log
    assert (stopped / "m_fold1.pt").read_bytes() == fold1                # fold 1 not trained again
    a = torch.load(whole / "m_fold2.pt")
    b = torch.load(stopped / "m_fold2.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)                       # fold 2 as in the uninterrupted run

    lost = folder / "resume_no_state"                                    # without the saved state it would differ
    lost.mkdir()
    shutil.copy(whole / "m_fold1.pt", lost / "m_fold1.pt")
    torch.save(dict(rng=engine.rng_state()), lost / "m_fold1.pt.done")   # some other state
    train(lost)
    c = torch.load(lost / "m_fold2.pt")
    assert not all(torch.equal(a[k], c[k]) for k in a)


def test_confusion_by_ahi(experiment, tmp_path):
    """Checkpoints predict the test nights again: same pooled confusion as results.json, split by AHI group."""
    import confusion_by_ahi
    import run_folds
    from sklearn.metrics import cohen_kappa_score, f1_score

    folder, _ = experiment
    out = tmp_path / "results"
    with contextlib.redirect_stdout(io.StringIO()):
        run_folds.main(["--model", "watchsleepnet", "--folds", str(folder / "folds.json"), "--sets", str(folder / "sets"),
                        "--output-dir", str(out), "--num-workers", "0", "--device", "cpu", "--batch-size", "2",
                        "--model-params", json.dumps(TINY["watchsleepnet"]), "--seeds", "0", "1", "--epochs", "1",
                        "--patience", "1", "--quiet", "--arms", "real", "gen_Deep-REM"])
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        report = confusion_by_ahi.main(["--run", str(out / "watchsleepnet"), "--folds", str(folder / "folds.json"),
                                        "--real", str(folder / "real"), "--arms", "real", "gen_Deep-REM",
                                        "--device", "cpu", "--output", str(tmp_path / "by_ahi.json")])
    text = log.getvalue()
    assert text.count("matches results.json: yes") == 4 and "NO" not in text
    assert "minus real: kappa" in text
    # AHI 5 k for S00(k+1): Normal S001, Mild S002-S003, Moderate S004-S006, Severe S007-S012
    assert {g: r["participants"] for g, r in report["real"].items()} == dict(Normal=1, Mild=2, Moderate=3, Severe=6)
    for arm in report:
        result = json.loads((out / "watchsleepnet" / arm / "seed0" / "results.json").read_text())
        total = np.sum([r["per_seed"]["0"]["confusion"] for r in report[arm].values()], axis=0)
        assert total.tolist() == result["pooled"]["confusion"]
    c = np.asarray(report["real"]["Severe"]["per_seed"]["1"]["confusion"])
    true = np.repeat(np.arange(4), c.sum(1))
    pred = np.concatenate([np.repeat(np.arange(4), row) for row in c])
    assert report["real"]["Severe"]["per_seed"]["1"]["kappa"] == pytest.approx(cohen_kappa_score(true, pred, labels=range(4)))
    assert report["real"]["Severe"]["per_seed"]["1"]["macro_f1"] == pytest.approx(
        f1_score(true, pred, labels=range(4), average="macro", zero_division=0))
    assert json.loads((tmp_path / "by_ahi.json").read_text())["arms"]["real"]["Mild"]["participants"] == 2


def test_run_folds_with_acc_inputs(experiment):
    import acc_inputs
    import ensemble_eval
    import run_folds

    folder, _ = experiment
    acc = folder / "acc"
    acc.mkdir(exist_ok=True)
    rng = np.random.default_rng(3)
    for path in sorted((folder / "real").glob("*.npz")):
        with np.load(path) as z:
            index = z["epoch_index"]
        grid = np.arange(int(index.max()) + 3)                         # the whole PSG grid around the night
        xyz = np.zeros((grid.size, 750, 3), np.float32)
        xyz[..., 2] = 1.0
        xyz += rng.normal(0, 0.05, xyz.shape).astype(np.float32)
        np.savez_compressed(acc / path.name, acc_xyz=xyz, epoch_index=grid)
    acc_inputs._CACHE.clear()
    out = folder / "results_acc"
    common = ["--model", "mambasleepnet", "--folds", str(folder / "folds.json"), "--sets", str(folder / "sets"),
              "--output-dir", str(out), "--num-workers", "0", "--device", "cpu", "--batch-size", "2",
              "--model-params", json.dumps(TINY["mambasleepnet"]), "--seeds", "0", "--epochs", "1", "--patience", "1",
              "--quiet", "--select", "kappa", "--arms", "real", "gen_Deep-REM"]
    with contextlib.redirect_stdout(io.StringIO()):
        check = run_folds.main(common + ["--inputs", "ibi+acc", "--acc", str(acc), "--check"])
        run_folds.main(common + ["--inputs", "ibi+acc", "--acc", str(acc)])
        summary = run_folds.main(common + ["--inputs", "acc", "--acc", str(acc), "--arms", "real"])
    assert check["status"] == "checked"
    assert {"real_acc", "gen_Deep-REM_acc", "real_acconly"} <= set(summary)
    run = out / "mambasleepnet_sel-kappa"
    both = json.loads((run / "real_acc" / "seed0" / "results.json").read_text())
    assert both["settings"]["inputs"]["inputs"] == "ibi+acc"
    assert both["settings"]["inputs"]["channels"] == ["ibi", "activity", "angle"]
    assert both["settings"]["model"]["num_features"] == 3
    assert both["pooled"]["epochs"] == sum(20 + k for k in range(12))
    only = json.loads((run / "real_acconly" / "seed0" / "results.json").read_text())
    assert only["settings"]["model"]["num_features"] == 2
    with contextlib.redirect_stdout(io.StringIO()):                    # each arm with its own inputs
        results = ensemble_eval.main(["--model", "mambasleepnet", "--folds", str(folder / "folds.json"),
                                      "--sets", str(folder / "sets"), "--results", str(run),
                                      "--arms", "real_acc", "real_acconly", "--seeds", "0", "--device", "cpu",
                                      "--combine", "real_acc+real_acconly", "real_acc+real_acc",
                                      "--hmm", "--tune-weights", "--weight-step", "0.25"])
    assert "ensemble + hmm" in results[0]["rows"] and {"weighted", "weighted + hmm"} <= set(results[2]["rows"])
    assert len(results[2]["weights"]) == len(json.loads((folder / "folds.json").read_text())["folds"])
    for r, single in zip(results, (both, only)):
        assert r["rows"]["seed 0"]["confusion"] == single["pooled"]["confusion"]
    assert [r["arm"] for r in results[2:]] == ["real_acc+real_acconly", "real_acc+real_acc"]
    assert results[3]["rows"]["ensemble"]["confusion"] == results[0]["rows"]["ensemble"]["confusion"]
    assert sum(map(sum, results[2]["rows"]["ensemble"]["confusion"])) == both["pooled"]["epochs"]
    run_folds.use_inputs(None)
    with pytest.raises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
        run_folds.main(common[:1] + ["watchsleepnet"] + common[2:] + ["--inputs", "acc", "--acc", str(acc)])
    with pytest.raises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
        run_folds.main(common + ["--inputs", "acc"])


def test_combination_averages_each_arms_seed_ensemble():
    import ensemble_eval

    rng = np.random.default_rng(0)
    folds = [dict(fold=1, val=["A"], test=["B"]), dict(fold=2, val=["B"], test=["A"])]
    true = {"A": rng.integers(0, 4, 30), "B": rng.integers(0, 4, 40)}

    def arm(n_seeds):
        return {s: [{sid: (true[sid], rng.dirichlet(np.ones(4), len(true[sid]))) for sid in true} for _ in folds]
                for s in range(n_seeds)}

    x, y = arm(3), arm(2)
    res = ensemble_eval.evaluate_combination(["x", "y"], dict(x=x, y=y), folds, 4, "macro_f1")
    trues, preds = [], []
    for i, fold in enumerate(folds):
        sid = fold["test"][0]
        mean_x = np.mean([x[s][i][sid][1] for s in x], axis=0)        # equal weight per arm, not per model
        mean_y = np.mean([y[s][i][sid][1] for s in y], axis=0)
        trues.append(true[sid]); preds.append(np.argmax((mean_x + mean_y) / 2, axis=1))
    import run_folds
    expected = run_folds.scores(np.concatenate(trues), np.concatenate(preds), 4)
    assert res["rows"]["ensemble"]["confusion"] == expected["confusion"]
    assert res["seeds"] == {"x": [0, 1, 2], "y": [0, 1]} and "ensemble + bias" in res["rows"]
    y[0][0]["B"] = (true["B"][::-1], y[0][0]["B"][1])                 # a different night: refused
    y[1][0]["B"] = (true["B"][::-1], y[1][0]["B"][1])
    with pytest.raises(ValueError):
        ensemble_eval.evaluate_combination(["x", "y"], dict(x=x, y=y), folds, 4, "macro_f1")
