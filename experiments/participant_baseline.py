r"""Each participant's personal baseline from the real night: the generator's "baseline" condition (CPU, new file only).

  python experiments/participant_baseline.py --real REAL_NIGHTS --output BASELINE.csv

For every real night (REAL_NIGHTS/<SID>.npz, the night_npz_real folder) it takes the usable scored 30-s windows
exactly as condition_r2.py does (at least --min-valid of the samples valid, at least --min-beats whole beats) and
writes one row per participant:
  SID, baseline_mean_ibi_ms   median over the night's windows of the window mean IBI (ms)
       baseline_log_sdnn      median over the night's windows of log(window SDNN in ms)
       epochs                 the number of windows used
Nights with fewer than --min-epochs usable windows are left out. The stage of a window is not used, only that it
was scored. dataset-generation-ppg50 reads the file with participant_condition "baseline" (baseline_path).
The output file is never overwritten. Only group-level numbers are printed.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics

from condition_r2 import night_rows                     # same windows and features as the R^2 check

FIELDS = ("SID", "baseline_mean_ibi_ms", "baseline_log_sdnn", "epochs")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real", type=Path, required=True, help="folder of the real night NPZ files (<SID>.npz)")
    parser.add_argument("--output", type=Path, required=True, help="CSV to write (must not exist)")
    parser.add_argument("--min-valid", type=float, default=0.5, help="share of valid samples a window needs")
    parser.add_argument("--min-beats", type=int, default=10)
    parser.add_argument("--min-epochs", type=int, default=20, help="usable windows a night needs")
    args = parser.parse_args(argv)
    if not 0 < args.min_valid <= 1 or args.min_beats < 3 or args.min_epochs < 1:
        parser.error("--min-valid in (0, 1], --min-beats >= 3, --min-epochs >= 1")
    return args


def baselines(real, min_valid=0.5, min_beats=10, min_epochs=20):
    """[(SID, median mean IBI ms, median log SDNN, windows)] and the SIDs left out."""
    rows, left_out = [], []
    for path in sorted(Path(real).glob("S*.npz")):
        windows = night_rows(path, min_valid, min_beats)
        if len(windows) < min_epochs:
            left_out.append(path.stem)
            continue
        rows.append((path.stem, statistics.median(w["mean_ibi"] for w in windows),
                     statistics.median(w["log_sdnn"] for w in windows), len(windows)))
    return rows, left_out


def quartiles(values):
    q = statistics.quantiles(values, n=4) if len(values) > 1 else [values[0]] * 3
    return f"median {q[1]:.3g} (IQR {q[0]:.3g}-{q[2]:.3g})"


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; never overwritten (use a new file name)")
    rows, left_out = baselines(args.real, args.min_valid, args.min_beats, args.min_epochs)
    if not rows:
        raise SystemExit(f"no usable nights in {args.real}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for sid, mean_ibi, log_sdnn, epochs in rows:
            writer.writerow((sid, f"{mean_ibi:.3f}", f"{log_sdnn:.5f}", epochs))
    print(f"{len(rows)} participants written to {args.output}; {len(left_out)} nights with fewer than "
          f"{args.min_epochs} usable windows left out")
    print(f"  baseline mean IBI (ms): {quartiles([r[1] for r in rows])}")
    print(f"  baseline log SDNN:      {quartiles([r[2] for r in rows])}")
    print(f"  usable windows / night: {quartiles([r[3] for r in rows])}")
    return dict(written=len(rows), left_out=len(left_out), output=str(args.output))


if __name__ == "__main__":
    main()
