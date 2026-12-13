r"""Seed ensembles and per-class bias adjustment for finished run_folds.py runs, without new training.

  python experiments/ensemble_eval.py --model mambasleepnet --folds FOLDS/folds.json --sets SETS \
      --results RESULTS/mambasleepnet_cw-sqrt_sel-kappa --arms real aug_gen_all [--seeds 0 1 2] \
      [--objective macro_f1] [--device cuda] [--output-dir DIR]

For every arm and fold it loads each seed's kept checkpoint (RESULTS/<arm>/seed<s>/<model>_fold<k>.pt, the files
run_folds.py writes) and predicts the fold's validation and test nights, which are real in every arm (they are
read from SETS/real/fold<f>). Per arm it then reports, on the test nights pooled over the folds:
  seed <s>            each seed alone (the same numbers as its results.json; a check)
  seed mean           the mean of the single seeds' metrics
  ensemble            the seeds' class probabilities averaged per epoch, then the most probable class
  seed <s> + bias     each seed with a per-class bias added to its log-probabilities, the biases tuned on that
                      fold's validation nights to maximise --objective (macro F1 by default, or kappa)
  seed mean + bias    the mean of those
  ensemble + bias     the ensemble with its own tuned biases
The biases never see a test night: they are chosen per fold on the validation participants, then applied to the
test participants of the same fold. Results go to OUTPUT/ensemble_<arms>.json and a table is printed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np

import run_folds as rf

GRID = np.round(np.arange(-3.0, 3.0001, 0.1), 2)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(rf.MODELS))
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--sets", type=Path, required=True, help="replacement sets; validation and test nights "
                        "are read from SETS/real/fold<k>")
    parser.add_argument("--results", type=Path, required=True, help="the run folder, e.g. "
                        "RESULTS/mambasleepnet_cw-sqrt_sel-kappa")
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--objective", choices=["macro_f1", "kappa"], default="macro_f1")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", type=Path, default=None, help="default: the --results folder")
    return parser.parse_args(argv)


def tune_bias(true, logp, n_classes, objective, rounds=3):
    """Per-class biases (class 0 fixed at 0) maximising the objective of argmax(logp + bias) on these epochs."""
    bias = np.zeros(n_classes)
    keep = true >= 0
    true, logp = true[keep], logp[keep]

    def value(b):
        s = rf.scores(true, np.argmax(logp + b, axis=1), n_classes)
        return s.get(objective, -1.0)

    best = value(bias)
    for _ in range(rounds):
        changed = False
        for c in range(1, n_classes):
            for g in GRID:
                trial = bias.copy()
                trial[c] = g
                v = value(trial)
                if v > best + 1e-9:
                    best, bias, changed = v, trial, True
        if not changed:
            break
    return bias, best


def predict_nights(model, engine, data_setup, folder, sids, device):
    """sid -> (true labels, class probabilities) for each night."""
    out = {}
    for sid in sids:
        true, _, probs, _ = engine.test_step(model, rf.loader(data_setup, folder, [sid], 1, False, 0), device,
                                             task=rf.TASK)
        out[sid] = (np.asarray(true, dtype=int), np.asarray(probs, dtype=np.float64).reshape(len(true), -1))
    return out


def pooled(nights_by_fold, part, folds, transform):
    """Pooled test (or validation) scores, transform(fold_index, probs) -> predicted classes."""
    trues, preds = [], []
    for i, fold in enumerate(folds):
        for sid in fold[part]:
            true, probs = nights_by_fold[i][sid]
            trues.append(true)
            preds.append(transform(i, probs))
    return np.concatenate(trues), np.concatenate(preds)


def evaluate_arm(arm, args, folds, modules, names, model_params, device):
    import torch

    config, data_setup, engine = modules
    n = len(names)
    probs = {}                                          # seed -> list over folds of {sid: (true, probs)}
    for seed in args.seeds:
        run = args.results / arm / f"seed{seed}"
        paths = [run / f"{args.model}_fold{k}.pt" for k in range(1, len(folds) + 1)]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            print(f"{arm} seed {seed}: skipped, missing {missing[0]}" + (f" and {len(missing) - 1} more" if len(missing) > 1 else ""))
            continue
        per_fold = []
        for fold, path in zip(folds, paths):
            model, _ = engine.setup_model_and_optimizer(model_name=args.model, model_params=model_params,
                                                        device=device, saved_model_path=None, learning_rate=1e-3,
                                                        weight_decay=1e-4, freeze_layers=False)
            model.load_state_dict(torch.load(path, map_location=device))
            folder = args.sets / "real" / f"fold{fold['fold']}"
            per_fold.append(predict_nights(model, engine, data_setup, folder, fold["val"] + fold["test"], device))
        probs[seed] = per_fold
    if not probs:
        return None

    def biased(nights_by_fold):
        """Per-fold biases tuned on validation, then test scores with them."""
        biases = []
        for i, fold in enumerate(folds):
            true = np.concatenate([nights_by_fold[i][s][0] for s in fold["val"]])
            logp = np.log(np.concatenate([nights_by_fold[i][s][1] for s in fold["val"]]) + 1e-12)
            biases.append(tune_bias(true, logp, n, args.objective)[0])
        t, p = pooled(nights_by_fold, "test", folds, lambda i, pr: np.argmax(np.log(pr + 1e-12) + biases[i], axis=1))
        return rf.scores(t, p, n), [b.round(2).tolist() for b in biases]

    rows = {}
    singles, singles_bias, bias_sets = [], [], {}
    for seed, nights in probs.items():
        t, p = pooled(nights, "test", folds, lambda i, pr: np.argmax(pr, axis=1))
        rows[f"seed {seed}"] = rf.scores(t, p, n)
        singles.append(rows[f"seed {seed}"])
        rows[f"seed {seed} + bias"], bias_sets[f"seed {seed}"] = biased(nights)
        singles_bias.append(rows[f"seed {seed} + bias"])
    seeds = sorted(probs)
    ensemble = [{sid: (probs[seeds[0]][i][sid][0], np.mean([probs[s][i][sid][1] for s in seeds], axis=0))
                 for sid in probs[seeds[0]][i]} for i in range(len(folds))]
    t, p = pooled(ensemble, "test", folds, lambda i, pr: np.argmax(pr, axis=1))
    rows["seed mean"] = mean_scores(singles, n)
    rows["ensemble"] = rf.scores(t, p, n)
    rows["seed mean + bias"] = mean_scores(singles_bias, n)
    rows["ensemble + bias"], bias_sets["ensemble"] = biased(ensemble)
    order = [f"seed {s}" for s in seeds] + ["seed mean", "ensemble"] + [f"seed {s} + bias" for s in seeds] \
        + ["seed mean + bias", "ensemble + bias"]
    return dict(arm=arm, seeds=seeds, objective=args.objective, rows={k: rows[k] for k in order}, biases=bias_sets)


def mean_scores(rows, n):
    keys = ("accuracy", "kappa", "macro_f1")
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out["f1"] = [float(np.mean([r["f1"][c] for r in rows])) for c in range(n)]
    return out


def table(results, names):
    lines = [f"{'arm':16s} {'variant':18s} {'acc':>6s} {'kappa':>6s} {'macroF1':>8s}  "
             + " ".join(f"{'F1_' + c:>9s}" for c in names)]
    for res in results:
        for variant, s in res["rows"].items():
            lines.append(f"{res['arm']:16s} {variant:18s} {s['accuracy']:6.3f} {s['kappa']:6.3f} {s['macro_f1']:8.3f}  "
                         + " ".join(f"{v:9.3f}" for v in s["f1"]))
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    import torch

    args = parse_args(argv)
    args.sets = args.sets.expanduser().resolve()
    args.results = args.results.expanduser().resolve()
    folds = json.loads(args.folds.read_text(encoding="utf-8"))["folds"]
    modules = rf.import_modeling()
    config, data_setup, _ = modules
    names = rf.class_names(data_setup)
    model_params = getattr(config, rf.MODELS[args.model]).to_dict()
    model_params["num_classes"] = len(names)
    if "output_size" in model_params:
        model_params["output_size"] = len(names)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    results = []
    for arm in args.arms:
        first = sorted((args.results / arm).glob("seed*/results.json"))
        params = dict(model_params)
        settings = json.loads(first[0].read_text(encoding="utf-8"))["settings"] if first else {}
        params.update(settings.get("model", {}))        # the scalar settings the arm was trained with
        rf.use_inputs(settings.get("inputs"))           # and its input channels (IBI, or IBI and ACC)
        res = evaluate_arm(arm, args, folds, modules, names, params, device)
        if res is not None:
            results.append(res)
    out_dir = (args.output_dir or args.results).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"ensemble_{'_'.join(args.arms)}.json"
    path.write_text(json.dumps(dict(classes=names, objective=args.objective, results=results), indent=1),
                    encoding="utf-8")
    print(table(results, names))
    print(f"written: {path}")
    return results


if __name__ == "__main__":
    main()
