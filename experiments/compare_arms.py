r"""Compare finished arms of one run folder: summary, every seed, every fold, and per-class recall and precision.

  python3 experiments/compare_arms.py RESULTS/<run> [--arms real aug_gen_all aug_gen_all_ctx] [--baseline real]

RESULTS/<run> is a folder run_folds.py writes, e.g. results/mambasleepnet_cw-sqrt_sel-kappa, holding
<arm>/seed<s>/results.json. Plain Python (no numpy), so it runs on a login node. Prints:
  summary    per arm: seeds, mean ± SD over seeds of kappa, macro F1 and F1 per class (pooled over the five
             test folds); under it the change against --baseline with the same seed, averaged, and in how many
             of the shared seeds the arm is higher (e.g. +0.034 2/3).
  seeds      every seed's pooled scores.
  folds      every fold's kappa, mean over seeds (which folds an arm wins or loses).
  classes    recall and precision per class and the share of epochs predicted as each class, from the confusion
             matrices summed over seeds; the first line gives the true share.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="a run folder: RESULTS/<model>_cw-..._sel-...")
    parser.add_argument("--arms", nargs="+", default=None, help="default: every arm with results, baseline first")
    parser.add_argument("--baseline", default="real")
    return parser.parse_args(argv)


def load(run, arms):
    found = {}
    for path in sorted(run.glob("*/seed*/results.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        found.setdefault(path.parent.parent.name, {})[r["seed"]] = r
    return {a: found[a] for a in arms if a in found}, [a for a in arms if a not in found]


def metrics(r, names):
    p = r["pooled"]
    return dict(kappa=p["kappa"], macro_f1=p["macro_f1"], **{f"F1 {n}": v for n, v in zip(names, p["f1"])})


def mean_sd(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def main(argv=None):
    args = parse_args(argv)
    run = args.run.expanduser()
    every = sorted({p.parent.parent.name for p in run.glob("*/seed*/results.json")})
    wanted = args.arms or ([args.baseline] if args.baseline in every else []) + [a for a in every if a != args.baseline]
    arms, missing = load(run, wanted)
    if not arms:
        raise SystemExit(f"no results in {run} for {wanted}")
    names = next(iter(next(iter(arms.values())).values()))["classes"]
    keys = ["kappa", "macro_f1"] + [f"F1 {n}" for n in names]
    width = max(len(a) for a in arms) + 2
    base = arms.get(args.baseline)
    out = dict(summary={}, missing=missing)

    print(f"== summary (mean ± SD over seeds; under it: minus {args.baseline}, same seed, and seeds higher)")
    print(f"{'arm':{width}s}{'n':>3s}" + "".join(f"{k:>16s}" for k in keys))
    for arm, seeds in arms.items():
        values = {k: [metrics(seeds[s], names)[k] for s in sorted(seeds)] for k in keys}
        row = {k: mean_sd(v) for k, v in values.items()}
        print(f"{arm:{width}s}{len(seeds):>3d}" + "".join(f"{m:>9.3f} ± {sd:.3f}" for m, sd in row.values()))
        entry = dict(seeds=sorted(seeds), **{k: dict(mean=m, sd=sd) for k, (m, sd) in row.items()})
        if base is not None and arm != args.baseline:
            shared = sorted(set(seeds) & set(base))
            if shared:
                cells = []
                for k in keys:
                    d = [metrics(seeds[s], names)[k] - metrics(base[s], names)[k] for s in shared]
                    higher = sum(x > 0 for x in d)
                    entry[k].update(diff=statistics.mean(d), higher=higher, shared=len(shared))
                    cells.append(f"{statistics.mean(d):+.3f} {higher}/{len(shared)}")
                print(f"{'  minus ' + args.baseline:{width + 3}s}" + "".join(f"{c:>16s}" for c in cells))
        out["summary"][arm] = entry

    print("\n== seeds (pooled over the folds)")
    print(f"{'arm':{width}s}{'seed':>5s}" + "".join(f"{k:>10s}" for k in keys))
    for arm, seeds in arms.items():
        for s in sorted(seeds):
            m = metrics(seeds[s], names)
            print(f"{arm:{width}s}{s:>5d}" + "".join(f"{m[k]:>10.3f}" for k in keys))

    print("\n== folds (kappa, mean over seeds)")
    out["folds"] = {}
    for arm, seeds in arms.items():
        per = {}
        for r in seeds.values():
            for f in r["per_fold"]:
                if f.get("kappa") is not None:
                    per.setdefault(f["fold"], []).append(f["kappa"])
        out["folds"][arm] = {k: statistics.mean(v) for k, v in sorted(per.items())}
        print(f"{arm:{width}s}" + "".join(f"   fold{k} {v:.3f}" for k, v in out["folds"][arm].items()))

    print("\n== classes (confusion summed over seeds)")
    print(f"{'':{width}s}" + "".join(f"{'rec ' + n:>11s}" for n in names) + "".join(f"{'prec ' + n:>12s}" for n in names)
          + "   predicted share " + "/".join(names))
    out["classes"] = {}
    true_share = None
    for arm, seeds in arms.items():
        c = [[0] * len(names) for _ in names]
        for r in seeds.values():
            for i, row in enumerate(r["pooled"]["confusion"]):
                for j, v in enumerate(row):
                    c[i][j] += v
        total = sum(map(sum, c))
        rows = [sum(c[i]) for i in range(len(names))]
        cols = [sum(c[i][j] for i in range(len(names))) for j in range(len(names))]
        rec = [c[i][i] / rows[i] if rows[i] else float("nan") for i in range(len(names))]
        prec = [c[j][j] / cols[j] if cols[j] else float("nan") for j in range(len(names))]
        share = [v / total for v in cols]
        if true_share is None:
            true_share = [v / total for v in rows]
            print(f"{'true share':{width}s}" + " " * (23 * len(names)) + "   " + " / ".join(f"{x:.2f}" for x in true_share))
        out["classes"][arm] = dict(recall=rec, precision=prec, predicted_share=share)
        print(f"{arm:{width}s}" + "".join(f"{x:>11.3f}" for x in rec) + "".join(f"{x:>12.3f}" for x in prec)
              + "   " + " / ".join(f"{x:.2f}" for x in share))
    if missing:
        print(f"\nno results yet for: {', '.join(missing)}")
    return out


if __name__ == "__main__":
    main()
