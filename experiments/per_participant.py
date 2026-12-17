r"""Per-participant kappa: distribution per arm, paired tests against a baseline, subgroups, one box plot.

  python experiments/per_participant.py --results RESULTS/mambasleepnet_cw-sqrt_sel-kappa \
      --arms real real_chunk1 real_chunk120 real_chunk480 [--baseline real] \
      [--folds FOLDS.json] [--meta participant_info.csv] [--young 40] \
      [--bootstrap 10000] [--output-dir DIR]

Reads <arm>/seed*/per_participant.csv (written by run_folds.py: one row per test participant with that
participant's own kappa) and averages each participant's kappa over the seeds. Every participant is tested once,
in their fold, so all arms are scored on the same people and can be compared participant by participant.
Prints
  distribution   per arm: participants, median and quartiles, mean +- SD, share with kappa <= 0
  paired         per arm against --baseline: median and mean difference, participants better / worse,
                 Wilcoxon signed-rank p (two-sided) and its Holm-adjusted value over the arms compared,
                 and percentile bootstrap 95% CIs of the mean and median difference (resampling participants)
  subgroups      per grouping (AHI from --folds; age < --young / >=, sex and BMI < 25 / 25-30 / >= 30 from --meta):
                 median kappa per arm and group, and whether kappa differs between the groups (Kruskal-Wallis
                 for three or more groups, Mann-Whitney U for two); then, per arm against --baseline, the median
                 gain per group and whether the gain differs between the groups (same tests). These p-values are
                 not adjusted for multiplicity: read them as exploratory. Group sizes only, no participant's
                 age, sex or BMI is printed
With --output-dir it writes per_participant_kappa.csv (participant x arm), per_participant_summary.json and
per_participant_kappa.png (box plot with every participant as a dot). A participant whose kappa is undefined
(e.g. a single scored stage) is left out of that arm; paired tests use the participants both arms have.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np

AHI_GROUPS = ("Normal <5", "Mild 5-15", "Moderate 15-30", "Severe >=30")
BMI_GROUPS = ("BMI <25", "BMI 25-30", "BMI >=30")
GROUP_ORDER = AHI_GROUPS + BMI_GROUPS


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True, help="a run folder of run_folds.py")
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--baseline", default="real")
    parser.add_argument("--folds", type=Path, default=None, help="folds.json (AHI per participant)")
    parser.add_argument("--meta", type=Path, default=None, help="DREAMT participant_info.csv (AGE)")
    parser.add_argument("--young", type=float, default=40.0)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0, help="bootstrap random seed")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.bootstrap < 100:
        parser.error("--bootstrap must be at least 100")
    return args


def read_arm(results, arm):
    """{participant: mean kappa over seeds}, {participant: fold}, seeds found."""
    values, folds, seeds = {}, {}, []
    for path in sorted((results / arm).glob("seed*/per_participant.csv")):
        seeds.append(path.parent.name)
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                try:
                    k = float(row["kappa"])
                except (TypeError, ValueError):
                    continue
                if math.isnan(k):
                    continue
                values.setdefault(row["subject"], []).append(k)
                folds[row["subject"]] = row.get("fold")
    return {s: statistics.fmean(v) for s, v in values.items()}, folds, seeds


def describe(values):
    v = np.asarray(sorted(values), dtype=float)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return dict(n=int(v.size), median=float(med), q1=float(q1), q3=float(q3), mean=float(v.mean()),
                sd=float(v.std(ddof=1)) if v.size > 1 else 0.0, share_le_0=float((v <= 0).mean()))


def wilcoxon_p(diff):
    from scipy.stats import wilcoxon

    diff = np.asarray(diff, dtype=float)
    if diff.size == 0 or np.all(diff == 0):
        return 1.0
    return float(wilcoxon(diff).pvalue)


def holm(pvalues):
    """Holm-adjusted p-values, in the input order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def bootstrap(diff, n, seed):
    rng = np.random.default_rng(seed)
    diff = np.asarray(diff, dtype=float)
    picks = rng.integers(0, diff.size, size=(n, diff.size))
    means, medians = diff[picks].mean(axis=1), np.median(diff[picks], axis=1)
    return dict(mean_ci=[float(x) for x in np.percentile(means, [2.5, 97.5])],
                median_ci=[float(x) for x in np.percentile(medians, [2.5, 97.5])])


def ahi_group(a):
    return AHI_GROUPS[0] if a < 5 else AHI_GROUPS[1] if a < 15 else AHI_GROUPS[2] if a < 30 else AHI_GROUPS[3]


def groups(args):
    """{participant: {"AHI": group, "age": group, "sex": group, "BMI": group}} from --folds and --meta."""
    out = {}
    if args.folds is not None:
        for sid, p in json.loads(args.folds.read_text(encoding="utf-8"))["participants"].items():
            if p.get("ahi") is not None:
                out.setdefault(sid, {})["AHI"] = ahi_group(float(p["ahi"]))
    if args.meta is not None:
        with args.meta.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                sid = (row.get("SID") or "").strip()
                if not sid:
                    continue
                tag = out.setdefault(sid, {})
                age = number(row.get("AGE"))
                if age is not None:
                    tag["age"] = f"younger <{args.young:g}" if age < args.young else f"older >={args.young:g}"
                sex = (row.get("GENDER") or row.get("SEX") or "").strip().upper()[:1]
                if sex in ("F", "M"):
                    tag["sex"] = "female" if sex == "F" else "male"
                bmi = number(row.get("BMI"))
                if bmi is not None:
                    tag["BMI"] = BMI_GROUPS[0] if bmi < 25 else BMI_GROUPS[1] if bmi < 30 else BMI_GROUPS[2]
    return out


def number(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) else value


def between_groups(samples):
    """p-value for a difference between the groups' values: Mann-Whitney U (2 groups) or Kruskal-Wallis (3+)."""
    from scipy.stats import kruskal, mannwhitneyu

    samples = [np.asarray(v, dtype=float) for v in samples if len(v) > 0]
    if len(samples) < 2 or all(np.all(v == samples[0][0]) for v in samples):
        return None
    if len(samples) == 2:
        return float(mannwhitneyu(samples[0], samples[1], alternative="two-sided").pvalue)
    return float(kruskal(*samples).pvalue)


def plot(per_arm, arms, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, dot = "#191919", "#666666", "#e6e6e6", "#257de0"
    fig, ax = plt.subplots(figsize=(1.8 + 1.6 * len(arms), 4.6), facecolor="#ffffff")
    data = [sorted(per_arm[a].values()) for a in arms]
    ax.boxplot(data, positions=range(len(arms)), widths=0.5, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#f2f2f2", edgecolor=ink2, linewidth=1),
               medianprops=dict(color=ink, linewidth=2), whiskerprops=dict(color=ink2),
               capprops=dict(color=ink2))
    rng = np.random.default_rng(0)
    for i, values in enumerate(data):
        ax.scatter(i + rng.uniform(-0.16, 0.16, len(values)), values, s=16, color=dot, alpha=0.55,
                   edgecolors="#ffffff", linewidths=0.6, zorder=3)
        ax.text(i + 0.29, np.median(values), f"{np.median(values):.3f}", va="center", ha="left", color=ink,
                fontsize=9)                                        # just right of the box (half width 0.25)
    ax.axhline(0, color="#bdbdbd", linewidth=0.8)
    ax.set_xticks(range(len(arms)), arms, rotation=15 if len(arms) > 4 else 0)
    ax.set_ylabel("Kappa per participant (mean over seeds)", color=ink2)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=ink2)
    n = len(data[0]) if data else 0
    fig.text(0.01, 0.01, f"Box: quartiles, line: median (labelled), whiskers: 1.5 IQR; one dot per participant "
             f"(n = {n}).", color=ink2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    arms = list(dict.fromkeys(args.arms))
    per_arm, seeds = {}, {}
    for arm in arms + ([args.baseline] if args.baseline not in arms else []):
        per_arm[arm], _, seeds[arm] = read_arm(args.results, arm)
        if not per_arm[arm]:
            raise SystemExit(f"no per_participant.csv under {args.results / arm}")
    summary = dict(baseline=args.baseline, seeds=seeds, distribution={}, paired={}, subgroups={})
    print(f"== per-participant kappa (mean over seeds)")
    print(f"{'arm':24s} {'seeds':>5s} {'n':>4s} {'median':>7s} {'IQR':>15s} {'mean ± SD':>15s} {'<= 0':>6s}")
    for arm in arms:
        d = describe(per_arm[arm].values())
        summary["distribution"][arm] = d
        print(f"{arm:24s} {len(seeds[arm]):5d} {d['n']:4d} {d['median']:7.3f} {d['q1']:7.3f}-{d['q3']:<7.3f}"
              f" {d['mean']:7.3f} ± {d['sd']:.3f} {100 * d['share_le_0']:5.1f}%")
    compared = [a for a in arms if a != args.baseline]
    if compared:
        rows = []
        for arm in compared:
            common = sorted(set(per_arm[arm]) & set(per_arm[args.baseline]))
            diff = [round(per_arm[arm][s] - per_arm[args.baseline][s], 9) for s in common]   # float noise = tie
            rows.append(dict(arm=arm, n=len(common), median_diff=float(np.median(diff)),
                             mean_diff=float(np.mean(diff)), better=int(sum(d > 0 for d in diff)),
                             worse=int(sum(d < 0 for d in diff)), p=wilcoxon_p(diff),
                             **bootstrap(diff, args.bootstrap, args.seed)))
        for row, p in zip(rows, holm([r["p"] for r in rows])):
            row["p_holm"] = p
            summary["paired"][row["arm"]] = row
        print(f"\n== paired against {args.baseline} (same participants; Wilcoxon signed-rank, two-sided; "
              f"bootstrap {args.bootstrap} resamples of participants)")
        print(f"{'arm':24s} {'n':>4s} {'median diff [95% CI]':>27s} {'mean diff [95% CI]':>27s} "
              f"{'better/worse':>13s} {'p':>9s} {'p Holm':>9s}")
        for r in rows:
            print(f"{r['arm']:24s} {r['n']:4d} {r['median_diff']:+7.3f} [{r['median_ci'][0]:+.3f}, "
                  f"{r['median_ci'][1]:+.3f}] {r['mean_diff']:+7.3f} [{r['mean_ci'][0]:+.3f}, {r['mean_ci'][1]:+.3f}]"
                  f" {r['better']:6d}/{r['worse']:<6d} {r['p']:9.2g} {r['p_holm']:9.2g}")
    tags = groups(args)
    for key in ("AHI", "age", "sex", "BMI"):
        names = sorted({t[key] for t in tags.values() if key in t},
                       key=lambda g: (GROUP_ORDER.index(g), g) if g in GROUP_ORDER else (len(GROUP_ORDER), g))
        if not names:
            continue
        summary["subgroups"][key] = dict(kappa={}, gain={})
        print(f"\n== kappa by {key} group: median (participants); p = difference between the groups"
              f" ({'Mann-Whitney U' if len(names) == 2 else 'Kruskal-Wallis'}, not adjusted)")
        print(f"{'arm':24s} " + " ".join(f"{g:>18s}" for g in names) + f" {'p':>9s}")
        for arm in arms:
            values = [[k for s, k in per_arm[arm].items() if tags.get(s, {}).get(key) == g] for g in names]
            p = between_groups(values)
            summary["subgroups"][key]["kappa"][arm] = dict(
                p=p, groups={g: dict(n=len(v), median=float(np.median(v)) if v else None)
                             for g, v in zip(names, values)})
            print(f"{arm:24s} " + " ".join(f"{f'{np.median(v):.3f} (n={len(v)})':>18s}" if v else f"{'-':>18s}"
                                         for v in values) + f" {'' if p is None else f'{p:9.2g}'}")
        if compared:
            print(f"-- gain over {args.baseline} by {key} group: median gain; p = does the gain differ between the groups")
            for arm in compared:
                gains = [[round(per_arm[arm][s] - per_arm[args.baseline][s], 9) for s in per_arm[arm]
                          if s in per_arm[args.baseline] and tags.get(s, {}).get(key) == g] for g in names]
                p = between_groups(gains)
                summary["subgroups"][key]["gain"][arm] = dict(
                    p=p, groups={g: dict(n=len(v), median=float(np.median(v)) if v else None)
                                 for g, v in zip(names, gains)})
                print(f"{arm:24s} " + " ".join(f"{f'{np.median(v):+.3f} (n={len(v)})':>18s}" if v else f"{'-':>18s}"
                                             for v in gains) + f" {'' if p is None else f'{p:9.2g}'}")
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        subjects = sorted(set().union(*(per_arm[a] for a in arms)))
        with (args.output_dir / "per_participant_kappa.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["subject", "ahi_group", "age_group", "sex", "bmi_group"] + arms)
            for s in subjects:
                t = tags.get(s, {})
                writer.writerow([s, t.get("AHI", ""), t.get("age", ""), t.get("sex", ""), t.get("BMI", "")]
                                + ["" if s not in per_arm[a] else f"{per_arm[a][s]:.4f}" for a in arms])
        (args.output_dir / "per_participant_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        plot(per_arm, arms, args.output_dir / "per_participant_kappa.png")
        print(f"\nwritten: {args.output_dir}/per_participant_kappa.csv, per_participant_summary.json, "
              f"per_participant_kappa.png")
    return summary


if __name__ == "__main__":
    main()
