"""run_folds --chunk-epochs: nights cut into chunks of L epochs for training and testing (tiny models, CPU)."""
from __future__ import annotations

import contextlib
import io
import json

import numpy as np
import pytest
import torch

from test_experiment_pipeline import TINY, experiment  # noqa: F401  (module fixture)
from test_make_replacement_sets import night


@pytest.fixture(autouse=True)
def whole_nights_afterwards():
    yield
    import run_folds
    run_folds.use_inputs(None)


def ssdataset(folder, sids):
    import data_setup

    with contextlib.redirect_stdout(io.StringIO()):
        return data_setup.SSDataset(dir=folder, dataset="dreamt_pibi", file_list=[f"{s}.npz" for s in sids],
                                    task="sleep_staging")


def test_chunks_cover_each_night_in_order(experiment):  # noqa: F811
    import run_folds

    folder, _ = experiment
    nights = folder / "sets" / "real" / "fold0"
    sid = sorted(p.stem for p in nights.glob("S*.npz"))[0]
    whole = ssdataset(nights, [sid])[0]
    n = whole[2]
    chunks = run_folds.NightChunks(ssdataset(nights, [sid]), 4)
    assert len(chunks) == -(-n // 4)
    assert [c[2] for c in chunks] == [min(4, n - s) for s in range(0, n, 4)]         # the last one shorter
    assert torch.equal(torch.cat([c[0] for c in chunks]), whole[0])
    assert torch.equal(torch.cat([c[1] for c in chunks]), whole[1])
    run_folds.use_inputs(dict(chunk_epochs=4))
    modules = run_folds.import_modeling()
    with contextlib.redirect_stdout(io.StringIO()):
        batches = list(run_folds.loader(modules[1], nights, [sid], 1, False, 0))
    assert len(batches) == 1                                                         # one night, one batch
    x, y, lengths, _ = batches[0]
    assert tuple(x.shape[:2]) == (len(chunks), 4) and lengths.tolist() == [c[2] for c in chunks]
    mask = torch.arange(4)[None, :] < lengths[:, None]
    assert torch.equal(y[mask], whole[1])                                            # in night order


def test_training_chunks_skip_unscored_epochs_and_keep_weights(tmp_path):
    import run_folds

    rng = np.random.default_rng(1)
    stages = np.array([5] * 6 + [1, 2, 3])                     # movement (no label) for 6 epochs, then scored
    np.savez_compressed(tmp_path / "S001__copy.npz", **night(stages, 0.0, rng))
    every = run_folds.NightChunks(ssdataset(tmp_path, ["S001__copy"]), 3)
    scored = run_folds.NightChunks(ssdataset(tmp_path, ["S001__copy"]), 3, weights=[0.5], labelled_only=True)
    assert len(every) == 3 and len(scored) == 1
    assert scored[0][1].tolist() == [1, 1, 2] and scored[0][4] == 0.5


def test_one_epoch_chunks_predict_each_window_alone(experiment):  # noqa: F811
    import run_folds

    folder, _ = experiment
    nights = folder / "sets" / "real" / "fold0"
    sid = sorted(p.stem for p in nights.glob("S*.npz"))[1]
    config, data_setup, engine = run_folds.import_modeling()
    params = config.MambaSleepNetConfig.to_dict()
    params.update(TINY["mambasleepnet"])
    torch.manual_seed(0)
    model, _ = engine.setup_model_and_optimizer("mambasleepnet", params, torch.device("cpu"))
    model.eval()
    run_folds.use_inputs(dict(chunk_epochs=1))
    with contextlib.redirect_stdout(io.StringIO()):
        true, pred, probs, _ = engine.test_step(model, run_folds.loader(data_setup, nights, [sid], 1, False, 0),
                                                torch.device("cpu"))
    x, y, n, _ = ssdataset(nights, [sid])[0]
    with torch.no_grad():
        alone = torch.softmax(model(x[:, None], torch.ones(n, dtype=torch.long)), dim=2)[:, 0]
    assert np.array_equal(np.asarray(true), y.numpy())
    np.testing.assert_allclose(np.asarray(probs), alone.numpy(), rtol=1e-5, atol=1e-6)


def test_run_folds_with_chunks(experiment):  # noqa: F811
    import ensemble_eval
    import run_folds

    folder, _ = experiment
    out = folder / "results_chunks"
    common = ["--model", "mambasleepnet", "--folds", str(folder / "folds.json"), "--sets", str(folder / "sets"),
              "--output-dir", str(out), "--num-workers", "0", "--device", "cpu", "--arms", "real",
              "--model-params", json.dumps(TINY["mambasleepnet"]), "--seeds", "0", "--epochs", "2",
              "--patience", "1", "--quiet", "--select", "kappa"]
    with contextlib.redirect_stdout(io.StringIO()):
        run_folds.main(common + ["--batch-size", "2"])
        assert run_folds.main(common + ["--chunk-epochs", "3", "--check"])["status"] == "checked"
        summary = run_folds.main(common + ["--chunk-epochs", "3"])
    run = out / "mambasleepnet_sel-kappa"
    whole = json.loads((run / "real" / "seed0" / "results.json").read_text())
    chunked = json.loads((run / "real_chunk3" / "seed0" / "results.json").read_text())
    assert chunked["pooled"]["epochs"] == whole["pooled"]["epochs"] == sum(20 + k for k in range(12))
    assert chunked["settings"]["inputs"]["chunk_epochs"] == 3 and whole["settings"]["inputs"]["chunk_epochs"] is None
    assert chunked["settings"]["batch_size"] == 4096                     # 32 x 750 / 3 = 8000, capped
    assert run_folds.chunk_batch(32, 120) == 200 and run_folds.chunk_batch(32, 480) == 50
    assert run_folds.chunk_batch(32, 1) == 4096
    assert "diff_vs_real_mean" in summary["real_chunk3"]["kappa"]
    with contextlib.redirect_stdout(io.StringIO()):
        results = ensemble_eval.main(["--model", "mambasleepnet", "--folds", str(folder / "folds.json"),
                                      "--sets", str(folder / "sets"), "--results", str(run), "--arms", "real_chunk3",
                                      "--seeds", "0", "--device", "cpu"])
    row = results[0]["rows"]["seed 0"]
    assert abs(row["kappa"] - chunked["pooled"]["kappa"]) < 1e-9          # re-predicted in chunks, as trained
    assert row["confusion"] == chunked["pooled"]["confusion"]
    assert run_folds.INPUTS["chunk_epochs"] is None                      # ensemble_eval leaves whole nights set


def test_inference_cost_on_cpu(tmp_path):
    import inference_cost
    import run_folds

    out = tmp_path / "cost.json"
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        result = inference_cost.main(["--no-gpu", "--night-epochs", "9", "--chunks", "1", "4", "night",
                                      "--repeats", "1", "--cpu-repeats", "1", "--output", str(out),
                                      "--model-params", json.dumps(TINY["mambasleepnet"])])
    rows = result["rows"]
    assert [(r["inputs"], r["chunk"]) for r in rows] == [(i, c) for i in ("ibi", "ibi+acc")
                                                       for c in ("30 s", "4 epochs", "night")]
    assert [r["batch_chunks"] for r in rows[:3]] == [9, 3, 1]
    assert [r["first_result_after"] for r in rows[:3]] == ["30 s", "2 min", "whole night"]
    assert all(r["cpu"]["median_ms"] > 0 for r in rows) and "gpu" not in rows[0]
    config, _, engine = run_folds.import_modeling()
    params = dict(config.MambaSleepNetConfig.to_dict(), **TINY["mambasleepnet"], num_features=1)
    model, _ = engine.setup_model_and_optimizer("mambasleepnet", params, torch.device("cpu"))
    assert result["parameters"]["ibi"]["total"] == sum(p.numel() for p in model.parameters())
    assert json.loads(out.read_text())["rows"][0]["chunk_epochs"] == 1
    assert "first result" in printed.getvalue()


def test_night_batch_pads_the_last_chunk():
    import inference_cost

    x, lengths = inference_cost.night_batch(10, 4, 1)
    assert tuple(x.shape) == (3, 4, 750) and lengths.tolist() == [4, 4, 2]
    assert torch.count_nonzero(x[2, 2:]) == 0 and torch.count_nonzero(x[2, :2]) > 0
    x, lengths = inference_cost.night_batch(10, None, 3)
    assert tuple(x.shape) == (1, 10, 3, 750) and lengths.tolist() == [10]


def test_plot_input_length(tmp_path):
    import plot_input_length

    classes = ["W", "Light", "Deep", "REM"]
    for folder, kappas in (("real_chunk1", [0.1, 0.2]), ("real_chunk120", [0.3]), ("real", [0.4, 0.5, 0.6])):
        for seed, k in enumerate(kappas):
            d = tmp_path / "run" / folder / f"seed{seed}"
            d.mkdir(parents=True)
            (d / "results.json").write_text(json.dumps(dict(seed=seed, classes=classes, pooled=dict(
                kappa=k, macro_f1=k + 0.1, f1=[k, k + 0.2, k / 2, k / 3]))))
    with contextlib.redirect_stdout(io.StringIO()):
        out = plot_input_length.main(["--results", str(tmp_path / "run"), "--output", str(tmp_path / "fig.png"),
                                      "--csv", str(tmp_path / "fig.csv")])
    table = out["table"]
    assert abs(table[("real", 1, "kappa")]["mean"] - 0.15) < 1e-12 and table[("real", 120, "kappa")]["sd"] == 0.0
    assert abs(table[("real", None, "f1_Deep")]["mean"] - 0.25) < 1e-12
    assert out["missing"] == ["real 4 h"]                               # 480 not run: left out and named
    assert (tmp_path / "fig.png").stat().st_size > 10_000
    assert len((tmp_path / "fig.csv").read_text().splitlines()) == 1 + 3 * 6
    assert [plot_input_length.name(c) for c in (1, 60, 90, 120, 180, 240, 480, None)] == \
        ["30 s", "30 min", "45 min", "1 h", "1.5 h", "2 h", "4 h", "Whole night"]
