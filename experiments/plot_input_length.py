r"""One figure: sleep-staging scores against input length (30 s, 1 h, 2 h, 4 h, whole night).

  python experiments/plot_input_length.py --results RESULTS/mambasleepnet_cw-sqrt_sel-kappa \
      [--arms real [aug_gen_all_shuffle ...]] [--chunks 1 120 240 480] [--cost COST.json] \
      [--output input_length.png] [--csv input_length.csv] [--note TEXT]

Reads every <arm>_chunk<L>/seed*/results.json (run_folds.py --chunk-epochs L) and <arm>/seed*/results.json (whole
nights) under --results, and plots per input length (L epochs of 30 s: 1 is 30 s, 120 is 1 h, 240 is 2 h) the
pooled test scores, mean +- SD over the seeds:
  left   overall: kappa and macro F1
  right  F1 per stage: Wake, Light, Deep, REM
One color per metric (the same in every panel); with several --arms (at most 3) each arm has its own line style
and marker. A length without results is left out of its line and named under the figure. --cost (the JSON of
inference_cost.py) adds a third panel: GPU time per night for IBI input. Every number is printed as a table
(and written with --csv). The figure format follows --output's extension (png, pdf, svg).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

METRICS = {"kappa": "Kappa", "macro_f1": "Macro F1", "f1_W": "F1 Wake", "f1_Light": "F1 Light",
           "f1_Deep": "F1 Deep", "f1_REM": "F1 REM"}
PANELS = (("Overall", ("kappa", "macro_f1")), ("F1 per stage", ("f1_W", "f1_Light", "f1_Deep", "f1_REM")))
COLORS = {"kappa": "#257de0", "macro_f1": "#f47230", "f1_W": "#00b894", "f1_Light": "#f2a600",
          "f1_Deep": "#ee7fac", "f1_REM": "#008a17"}             # categorical slots 1-6, in order
STYLES = (("-", "o"), ("--", "s"), (":", "^"))
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True, help="a run folder of run_folds.py")
    parser.add_argument("--arms", nargs="+", default=["real"])
    parser.add_argument("--chunks", type=int, nargs="+", default=[1, 120, 480])
    parser.add_argument("--cost", type=Path, default=None, help="inference_cost.py JSON: adds a GPU-time panel")
    parser.add_argument("--output", type=Path, default=Path("input_length.png"))
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--note", default=None, help="one more line under the figure")
    args = parser.parse_args(argv)
    if len(args.arms) > len(STYLES):
        parser.error(f"at most {len(STYLES)} arms in one figure")
    if any(c < 1 for c in args.chunks):
        parser.error("--chunks must be positive")
    return args


def name(chunk):
    """30 s, 45 min, 2 h, 1.5 h ... for a chunk of 30-s epochs; None is the whole night."""
    if chunk is None:
        return "Whole night"
    seconds = 30 * chunk
    if seconds < 60:
        return f"{seconds} s"
    if seconds % 3600 == 0:
        return f"{seconds // 3600} h"
    if seconds < 3600 and seconds % 60 == 0:
        return f"{seconds // 60} min"
    return f"{seconds / 3600:.1f} h"


def value(result, metric):
    pooled = result["pooled"]
    if metric.startswith("f1_"):
        return pooled["f1"][result["classes"].index(metric[3:])]
    return pooled[metric]


def collect(results, arms, lengths):
    """{(arm, chunk, metric): dict(mean, sd, n, seeds)} for every length with at least one finished seed."""
    table = {}
    for arm in arms:
        for chunk in lengths:
            folder = results / (arm if chunk is None else f"{arm}_chunk{chunk}")
            runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("seed*/results.json"))]
            for metric in METRICS:
                values = [value(r, metric) for r in runs]
                if values:
                    table[(arm, chunk, metric)] = dict(mean=statistics.fmean(values), n=len(values),
                                                       sd=statistics.stdev(values) if len(values) > 1 else 0.0,
                                                       seeds=sorted(r["seed"] for r in runs))
    return table


def spread(ys, gap):
    """Label heights: the line-end heights pushed apart to at least `gap`, order kept."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    placed = [0.0] * len(ys)
    last = None
    for i in order:
        placed[i] = ys[i] if last is None else max(ys[i], last + gap)
        last = placed[i]
    shift = (sum(placed) - sum(ys)) / len(ys)              # re-centre on the line ends
    return [p - shift for p in placed]


def gpu_times(cost, lengths):
    rows = json.loads(Path(cost).read_text(encoding="utf-8"))["rows"]
    out = {}
    for r in rows:
        if r["inputs"] == "ibi" and "gpu" in r and r["chunk_epochs"] in lengths:
            out[r["chunk_epochs"]] = r["gpu"]["median_ms"]
    return out


def plot(table, args, lengths, missing):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    panels = list(PANELS) + ([("GPU time per night", ())] if args.cost else [])
    fig, axes = plt.subplots(1, len(panels), figsize=(5.0 * len(panels), 4.4), facecolor=SURFACE)
    xs = list(range(len(lengths)))
    tops = [t["mean"] + t["sd"] for t in table.values()]
    lows = [t["mean"] - t["sd"] for t in table.values()]
    y_top = min(1.0, math.floor(max(tops, default=0.5) * 10 + 1) / 10)
    low = min(lows, default=0.0)
    y_low = 0.0 if low >= 0 else math.floor(low * 10) / 10
    several = len(args.arms) > 1
    for ax, (title, metrics) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bdbdbd")
        ax.tick_params(colors=INK_2, labelsize=10)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, color=INK, fontsize=12, loc="left", pad=10)
        ax.set_xticks(xs, [name(c) for c in lengths])
        ax.set_xlim(-0.35, len(lengths) - 1 + (1.0 if metrics else 0.35))
        ax.set_xlabel("Input length (context the model sees)", color=INK_2, fontsize=10)
        if not metrics:                                    # the cost panel
            times = gpu_times(args.cost, lengths)
            pts = [(x, times[c]) for x, c in zip(xs, lengths) if c in times]
            if pts:
                ax.plot(*zip(*pts), color=INK_2, linewidth=2, marker="o", markersize=7,
                        markeredgecolor=SURFACE, markeredgewidth=1.5)
                for x, t in pts:
                    ax.annotate(f"{t:.0f} ms", (x, t), textcoords="offset points", xytext=(0, 9), ha="center",
                                color=INK, fontsize=9)
                ax.set_ylim(0, max(t for _, t in pts) * 1.25)
            ax.set_ylabel("Median GPU time per night (ms)", color=INK_2, fontsize=10)
            continue
        ax.set_ylim(y_low, y_top)
        ax.set_ylabel("Score (test folds pooled)", color=INK_2, fontsize=10)
        ends = []
        for metric in metrics:
            for (style, marker), arm in zip(STYLES, args.arms):
                pts = [(x, table[(arm, c, metric)]) for x, c in zip(xs, lengths) if (arm, c, metric) in table]
                if not pts:
                    continue
                ax.errorbar([p[0] for p in pts], [p[1]["mean"] for p in pts], yerr=[p[1]["sd"] for p in pts],
                            color=COLORS[metric], linestyle=style, linewidth=2, marker=marker, markersize=7,
                            markeredgecolor=SURFACE, markeredgewidth=1.5, elinewidth=1.2, capsize=3, zorder=3)
                ends.append((metric, pts[-1][0], pts[-1][1]["mean"]))
        # one label per metric, beside its line ends (the arms are told apart by line style in the legend)
        labels = []
        for metric in metrics:
            mine = [(x, y) for m, x, y in ends if m == metric]
            if mine:
                labels.append((metric, max(x for x, _ in mine), statistics.fmean(y for _, y in mine)))
        heights = spread([y for _, _, y in labels], gap=(y_top - y_low) * 0.055)
        for (metric, x, y), h in zip(labels, heights):
            ax.plot([x + 0.08, x + 0.2], [y, h], color=COLORS[metric], linewidth=1, zorder=2)
            ax.text(x + 0.24, h, METRICS[metric], color=INK, fontsize=9.5, va="center")
    if several:
        handles = [Line2D([], [], color=INK_2, linestyle=s, marker=m, markersize=6, linewidth=1.5, label=arm)
                   for (s, m), arm in zip(STYLES, args.arms)]
        fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=9.5, ncol=len(handles),
                   labelcolor=INK_2)
    seeds = sorted({t["n"] for t in table.values()})
    lines = [f"MambaSleepNet, IBI input; mean ± SD over {'-'.join(map(str, seeds[::max(1, len(seeds) - 1)]))} "
             f"seeds; 5-fold cross-validation by participant, test folds pooled."]
    if missing:
        lines.append("No results yet: " + "; ".join(missing) + ".")
    if args.note:
        lines.append(args.note)
    fig.text(0.01, 0.01, "\n".join(lines), color=INK_2, fontsize=9, va="bottom")
    fig.tight_layout(rect=(0, 0.05 + 0.03 * (len(lines) - 1), 1, 0.95 if several else 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    lengths = sorted(set(args.chunks)) + [None]
    table = collect(args.results, args.arms, lengths)
    if not table:
        raise SystemExit(f"no results for {args.arms} in {args.results}")
    missing = [f"{arm} {name(c)}" for arm in args.arms for c in lengths if (arm, c, "kappa") not in table]
    rows = [dict(arm=arm, input_length=name(c), chunk_epochs="night" if c is None else c, metric=m,
                 mean=round(t["mean"], 4), sd=round(t["sd"], 4), seeds=" ".join(map(str, t["seeds"])))
            for (arm, c, m), t in table.items()]
    print(f"{'arm':22s} {'input':12s} " + " ".join(f"{METRICS[m]:>15s}" for m in METRICS))
    for arm in args.arms:
        for c in lengths:
            cells = [table.get((arm, c, m)) for m in METRICS]
            if any(cells):
                print(f"{arm:22s} {name(c):12s} " + " ".join(
                    f"{t['mean']:7.3f} ± {t['sd']:.3f}" if t else f"{'-':>15s}" for t in cells)
                    + f"   (seeds {' '.join(map(str, cells[0]['seeds']))})")
    if missing:
        print("no results yet: " + ", ".join(missing))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    plot(table, args, lengths, missing)
    print(f"written: {args.output}")
    return dict(table=table, missing=missing)


if __name__ == "__main__":
    main()
