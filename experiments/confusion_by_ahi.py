r"""Confusion matrices per AHI group for finished arms: the saved fold checkpoints predict the test nights again.

  python experiments/confusion_by_ahi.py --run RESULTS/<run> --folds FOLDS/folds.json --real REAL \
      [--arms real aug_gen_all] [--seeds 0 1 2] [--output by_ahi.json]

RESULTS/<run> is a run folder of run_folds.py (e.g. results/mambasleepnet_cw-sqrt_sel-kappa); each
<arm>/seed<s>/ holds <model>_fold<k>.pt (k = 1..5 in folds.json order) and results.json. REAL is the folder of the
real nights: every test participant is real in every arm, so the test nights are read from there, with their
AHI (the NPZ's ahi). For every arm and seed, each fold's checkpoint predicts its test participants as in
run_folds.py; the summed confusion matrix of the seed is checked against results.json (pooled), so these are the
same predictions the reported scores came from. AHI groups as in the engine: Normal < 5, Mild 5-15,
Moderate 15-30, Severe >= 30 (events per hour).
Prints per arm and AHI group: participants, test epochs, kappa and macro F1 (mean ± SD over seeds), then the
confusion matrix summed over seeds as row percentages (recall per true class, predicted share in the last row)
and as mean epochs per seed; under the second arm onwards, the change in kappa and macro F1 against the first
arm, same seed. MambaSleepNet needs a GPU (mamba_ssm). --output writes everything as JSON (never overwritten).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_folds  # noqa: E402

GROUPS = (("Normal", 0, 5), ("Mild", 5, 15), ("Moderate", 15, 30), ("Severe", 30, float("inf")))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="RESULTS/<run>, holding <arm>/seed<s>/")
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True, help="folder of the real nights (test nights, AHI)")
    parser.add_argument("--arms", nargs="+", default=["real", "aug_gen_all"])
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="default: every seed with results")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def group_of(ahi):
    for name, low, high in GROUPS:
        if low <= ahi < high:
            return name
    return "unknown"


def metrics(confusion):
    c = np.asarray(confusion, dtype=float)
    n = c.sum()
    if n == 0:
        return dict(kappa=float("nan"), macro_f1=float("nan"))
    p_o = np.trace(c) / n
    p_e = float((c.sum(0) * c.sum(1)).sum()) / n ** 2
    kappa = (p_o - p_e) / (1 - p_e) if p_e < 1 else 0.0
    tp, pred, true = np.diag(c), c.sum(0), c.sum(1)
    f1 = np.where(pred + true > 0, 2 * tp / np.maximum(pred + true, 1), 0.0)
    return dict(kappa=float(kappa), macro_f1=float(f1.mean()))


def model_params(modules, model, saved, n_classes):
    config = modules[0]
    params = getattr(config, run_folds.MODELS[model]).to_dict()
    params["num_classes"] = n_classes
    if "output_size" in params:
        params["output_size"] = n_classes
    params.update({k: v for k, v in saved.items() if k in params})
    return params


def predict_seed(folder, folds, real, modules, device):
    """{sid: confusion} for one arm and seed, and its results.json."""
    import torch

    config, data_setup, engine = modules
    result = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    names, model = result["classes"], result["model"]
    params = model_params(modules, model, result["settings"].get("model", {}), len(names))
    run_folds.use_inputs(result["settings"].get("inputs"))
    out = {}
    for k, fold in enumerate(folds, start=1):
        path = folder / f"{model}_fold{k}.pt"
        if not path.is_file():
            raise SystemExit(f"no checkpoint {path}")
        net, _ = engine.setup_model_and_optimizer(model_name=model, model_params=params, device=device,
                                                  saved_model_path=None, learning_rate=1e-3, weight_decay=0.0,
                                                  freeze_layers=False)
        net.load_state_dict(torch.load(path, map_location=device))
        for sid in fold["test"]:
            true, pred, _, _ = engine.test_step(net, run_folds.loader(data_setup, real, [sid], 1, False, 0), device,
                                                task=run_folds.TASK)
            out[sid] = run_folds.scores(true, pred, len(names)).get("confusion", np.zeros((len(names),) * 2).tolist())
    return out, result


def main(argv=None):
    args = parse_args(argv)
    if args.output is not None and args.output.exists():
        raise SystemExit(f"never overwritten: {args.output}")
    import torch

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    folds = json.loads(args.folds.read_text(encoding="utf-8"))["folds"]
    modules = run_folds.import_modeling()
    ahi = {}
    for fold in folds:
        for sid in fold["test"]:
            with np.load(args.real / f"{sid}.npz") as z:
                ahi[sid] = float(z["ahi"]) if "ahi" in z else float("nan")
    groups = {sid: group_of(a) for sid, a in ahi.items()}
    order = [g for g, _, _ in GROUPS] + (["unknown"] if "unknown" in groups.values() else [])

    report, names = {}, None
    for arm in args.arms:
        seeds = args.seeds or sorted(int(p.parent.name[4:]) for p in (args.run / arm).glob("seed*/results.json"))
        if not seeds:
            raise SystemExit(f"no finished seeds in {args.run / arm}")
        per_seed = {}
        for seed in seeds:
            confusion, result = predict_seed(args.run / arm / f"seed{seed}", folds, args.real, modules, device)
            names = result["classes"]
            total = np.sum([confusion[s] for s in confusion], axis=0)
            same = total.tolist() == result["pooled"]["confusion"]
            print(f"{arm} seed {seed}: {len(confusion)} test nights, matches results.json: {'yes' if same else 'NO'}")
            per_seed[seed] = confusion
        report[arm] = {}
        for g in order:
            sids = [s for s in groups if groups[s] == g]
            if not sids:
                continue
            mats = {seed: np.sum([per_seed[seed][s] for s in sids], axis=0) for seed in seeds}
            scores = {seed: metrics(m) for seed, m in mats.items()}
            summed = np.sum(list(mats.values()), axis=0)
            report[arm][g] = dict(participants=len(sids), epochs_per_seed=int(summed.sum() / len(seeds)),
                                  ahi_range=[min(ahi[s] for s in sids), max(ahi[s] for s in sids)],
                                  per_seed={str(seed): dict(confusion=m.tolist(), **scores[seed]) for seed, m in mats.items()},
                                  confusion_summed=summed.tolist())

    def pm(values):
        values = [v for v in values if v == v]
        if not values:
            return "  n/a"
        return f"{statistics.mean(values):.3f} ± {statistics.stdev(values) if len(values) > 1 else 0.0:.3f}"

    base = args.arms[0]
    for arm in args.arms:
        print(f"\n===== {arm}")
        for g, r in report[arm].items():
            ks = [r["per_seed"][s]["kappa"] for s in r["per_seed"]]
            fs = [r["per_seed"][s]["macro_f1"] for s in r["per_seed"]]
            print(f"\n-- {g} (AHI {r['ahi_range'][0]:.1f}-{r['ahi_range'][1]:.1f}): {r['participants']} participants, "
                  f"{r['epochs_per_seed']} test epochs; kappa {pm(ks)}, macro F1 {pm(fs)}")
            if arm != base and g in report[base]:
                shared = [s for s in r["per_seed"] if s in report[base][g]["per_seed"]]
                dk = [r["per_seed"][s]["kappa"] - report[base][g]["per_seed"][s]["kappa"] for s in shared]
                df = [r["per_seed"][s]["macro_f1"] - report[base][g]["per_seed"][s]["macro_f1"] for s in shared]
                if shared:
                    print(f"   minus {base}: kappa {statistics.mean(dk):+.3f} ({sum(d > 0 for d in dk)}/{len(dk)}), "
                          f"macro F1 {statistics.mean(df):+.3f} ({sum(d > 0 for d in df)}/{len(df)})")
            c = np.asarray(r["confusion_summed"], dtype=float)
            seeds_n = len(r["per_seed"])
            print("   true \\ predicted (row %)" + " " * 4 + "".join(f"{n:>8}" for n in names)
                  + "    |  mean epochs per seed" + "".join(f"{n:>8}" for n in names))
            for i, n in enumerate(names):
                row = c[i] / c[i].sum() * 100 if c[i].sum() else np.zeros(len(names))
                print(f"   {n:<28}" + "".join(f"{v:8.1f}" for v in row) + "    |  " + " " * 20
                      + "".join(f"{v / seeds_n:8.0f}" for v in c[i]))
            share = c.sum(0) / c.sum() * 100 if c.sum() else np.zeros(len(names))
            true_share = c.sum(1) / c.sum() * 100 if c.sum() else np.zeros(len(names))
            print(f"   {'predicted share %':<28}" + "".join(f"{v:8.1f}" for v in share))
            print(f"   {'true share %':<28}" + "".join(f"{v:8.1f}" for v in true_share))
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(dict(classes=names, groups=[list(g[:2]) + [g[2] if g[2] != float("inf") else None] for g in GROUPS],
                           ahi=ahi, arms=report), stream, indent=1)
        print(f"\nwrote {args.output}")
    return report


if __name__ == "__main__":
    main()
