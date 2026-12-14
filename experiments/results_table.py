r"""One table of every result in a run folder: single models (mean over seeds), seed ensembles and combinations.

  python3 experiments/results_table.py RESULTS/<run> [--arms real cal ...] [--bias] [--csv table.csv]

Plain Python (no numpy), so it runs on a login node; reads only. Single models: <arm>/seed<s>/results.json,
the mean over the seeds of the scores pooled over the test folds (as compare_arms.py). Seed ensembles and
combinations (A+B): the ensemble_*.json files ensemble_eval.py wrote; one found in several files is taken from
the newest. --bias takes the '+ bias' rows (per-fold biases tuned on validation) instead of the plain argmax.
Prints a markdown table, then the finished arms that have no seed ensemble or no combination with real_acc yet,
with the ensemble_eval.py command that fills them (a GPU job: about a minute or two per arm).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

FIRST = ("real", "real_acc", "real_acconly")
PARTNER = "real_acc"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="a run folder: RESULTS/<model>_cw-..._sel-...")
    parser.add_argument("--arms", nargs="+", default=None, help="default: every arm; combinations of these "
                        "(and real_acc) only")
    parser.add_argument("--bias", action="store_true", help="the '+ bias' rows of ensembles and combinations")
    parser.add_argument("--seeds", type=int, default=3, help="seeds a finished arm has")
    parser.add_argument("--csv", type=Path, default=None)
    return parser.parse_args(argv)


def ordered(names):
    return [n for n in FIRST if n in names] + sorted(n for n in names if n not in FIRST)


def single_rows(run):
    """{arm: (scores, seeds, classes)}: the mean over seeds of the pooled scores."""
    found = {}
    for path in sorted(run.glob("*/seed*/results.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        found.setdefault(path.parent.parent.name, {})[r["seed"]] = r
    out = {}
    for arm, seeds in found.items():
        rs = [seeds[s] for s in sorted(seeds)]
        classes = rs[0]["classes"]
        scores = dict(kappa=statistics.mean(r["pooled"]["kappa"] for r in rs),
                      macro_f1=statistics.mean(r["pooled"]["macro_f1"] for r in rs),
                      f1=[statistics.mean(r["pooled"]["f1"][c] for r in rs) for c in range(len(classes))])
        out[arm] = (scores, sorted(seeds), classes)
    return out


def ensemble_rows(run, variant):
    """({arm: (scores, n seeds, file)}, {combination: (scores, n seeds, file)}, classes) from ensemble_*.json."""
    arms, combos, classes = {}, {}, None
    for path in sorted(run.glob("ensemble_*.json"), key=lambda p: (p.stat().st_mtime, p.name)):
        data = json.loads(path.read_text(encoding="utf-8"))
        classes = classes or data.get("classes")
        for res in data.get("results", []):
            row = res.get("rows", {}).get(variant)
            if row is None:
                continue
            if "arms" in res:
                n = min(len(v) for v in res["seeds"].values()) if res.get("seeds") else 0
                combos[res["arm"]] = (row, n, path.name)
            else:
                arms[res["arm"]] = (row, len(res.get("seeds", [])), path.name)
    return arms, combos, classes


def main(argv=None):
    args = parse_args(argv)
    run = args.run.expanduser()
    singles = single_rows(run)
    variant = "ensemble + bias" if args.bias else "ensemble"
    ensembles, combos, ens_classes = ensemble_rows(run, variant)
    if not singles and not ensembles and not combos:
        raise SystemExit(f"no results in {run}")
    classes = next(iter(singles.values()))[2] if singles else ens_classes
    keep = set(args.arms) if args.arms else None
    if keep is not None:
        singles = {a: v for a, v in singles.items() if a in keep}
        ensembles = {a: v for a, v in ensembles.items() if a in keep}
        combos = {c: v for c, v in combos.items() if all(p in keep or p == PARTNER for p in c.split("+"))}

    header = ["", "n", "Kappa", "Macro F1"] + [f"F1 {c}" for c in classes]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    table = []

    def section(title, rows):
        if not rows:
            return
        lines.append("| " + " | ".join([f"**{title}**"] + [""] * (len(header) - 1)) + " |")
        for name, scores, n in rows:
            cells = [f"{scores['kappa']:.3f}", f"{scores['macro_f1']:.3f}"] + [f"{v:.3f}" for v in scores["f1"]]
            lines.append("| " + " | ".join([name, str(n)] + cells) + " |")
            table.append([title, name, n, scores["kappa"], scores["macro_f1"], *scores["f1"]])

    section("single model (mean over seeds)", [(a, singles[a][0], len(singles[a][1])) for a in ordered(singles)])
    section(f"seed ensemble{' + bias' if args.bias else ''}",
            [(a, ensembles[a][0], ensembles[a][1]) for a in ordered(ensembles)])
    combo_names = sorted(combos, key=lambda c: (c.count("+"), c))
    section(f"combination{' + bias' if args.bias else ''}", [(c, combos[c][0], combos[c][1]) for c in combo_names])
    print("\n".join(lines))
    print("\nn: seeds (single models, ensembles) or the fewest seeds of any part (combinations)")

    finished = [a for a in ordered(singles) if len(singles[a][1]) >= args.seeds]
    unfinished = [a for a in ordered(singles) if len(singles[a][1]) < args.seeds]
    no_ensemble = [a for a in finished if a not in ensembles]
    no_combo = [a for a in finished if a != PARTNER and f"{PARTNER}+{a}" not in combos] if PARTNER in finished else []
    if unfinished:
        print(f"\nfewer than {args.seeds} seeds: " + ", ".join(f"{a} ({len(singles[a][1])})" for a in unfinished))
    if no_ensemble or no_combo:
        model = run.name.split("_cw-")[0]
        print(f"\nno seed ensemble yet: {', '.join(no_ensemble) or '-'}")
        print(f"no {PARTNER}+ combination yet: {', '.join(no_combo) or '-'}")
        print("fill them (GPU debugjob, the classifier environment; split into smaller runs if it is long):")
        parts = [f"python experiments/ensemble_eval.py --model {model} --folds $D/folds.json --sets $D/sets "
                 f"--results {run}"]
        if no_ensemble:
            parts.append("--arms " + " ".join(no_ensemble))
        if no_combo:
            parts.append("--combine " + " ".join(f"{PARTNER}+{a}" for a in no_combo))
        print("  " + " \\\n    ".join(parts))
    if args.csv is not None:
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["section", "arm", "n", "kappa", "macro_f1"] + [f"f1_{c}" for c in classes])
            writer.writerows(table)
        print(f"\nwritten: {args.csv}")
    return dict(singles=singles, ensembles=ensembles, combinations=combos, no_ensemble=no_ensemble,
                no_combination=no_combo)


if __name__ == "__main__":
    main()
