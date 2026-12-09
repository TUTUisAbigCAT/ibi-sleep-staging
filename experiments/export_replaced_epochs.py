r"""The epochs a replacement arm replaced, per fold and training participant, as JSON (reads an arm; new files).

  python experiments/export_replaced_epochs.py --folds FOLDS/folds.json --arm SETS/gen_random20 \
      --output "SELECTION/gen_random20_fold{fold}.json"

For every fold, every training night of the arm (SETS/<arm>/fold<k>/<SID>.npz, written by
make_replacement_sets.py) gives the rows whose replaced flag is set: {"<SID>": [rows], ...} in the fold's file.
dataset-generation-ppg50's generate_context_bridge.py regenerates exactly those rows from their real
neighbours; a replacement arm built from those nights with the same arm spec and --seed then takes the same
rows (compare with --check-against). Files are written with sorted keys, so two exports of the same epochs
are byte-identical. An existing output file is never overwritten.
  --check-against OTHER_ARM   print whether OTHER_ARM replaced the same rows (nothing written)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EPOCH = 750


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--arm", type=Path, required=True, help="SETS/<arm>, with fold<k>/<SID>.npz")
    parser.add_argument("--output", default=None, help="a fold's JSON file, with {fold}")
    parser.add_argument("--check-against", type=Path, default=None, help="another arm folder to compare with")
    return parser.parse_args(argv)


def replaced_rows(arm, fold):
    out = {}
    for sid in fold["train"]:
        with np.load(Path(arm) / f"fold{fold['fold']}" / f"{sid}.npz") as z:
            if "replaced" not in z.files:
                raise SystemExit(f"{arm}: {sid} of fold {fold['fold']} has no replaced flags (not a replacement arm?)")
            flags = z["replaced"].reshape(-1, EPOCH)[:, 0].astype(bool)
        out[sid] = np.flatnonzero(flags).tolist()
    return out


def main(argv=None):
    args = parse_args(argv)
    folds = json.loads(args.folds.read_text(encoding="utf-8"))["folds"]
    if args.check_against is not None:
        same = True
        for fold in folds:
            a, b = replaced_rows(args.arm, fold), replaced_rows(args.check_against, fold)
            differ = sorted(s for s in a if a[s] != b.get(s))
            same &= not differ
            print(f"fold {fold['fold']}: {'same rows' if not differ else 'DIFFERENT rows for ' + ', '.join(differ)}")
        print("all folds replace the same rows" if same else "the arms replace different rows")
        return same
    if not args.output or "{fold}" not in args.output:
        raise SystemExit("--output needs a file pattern with {fold}")
    targets = [Path(args.output.format(fold=f["fold"])).expanduser() for f in folds]
    existing = [str(t) for t in targets if t.exists()]
    if existing:
        raise SystemExit(f"never overwritten: {existing}")
    for fold, target in zip(folds, targets):
        rows = replaced_rows(args.arm, fold)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(rows, sort_keys=True), encoding="utf-8")
        print(f"fold {fold['fold']}: {len(rows)} nights, {sum(map(len, rows.values()))} epochs -> {target}")
    return targets


if __name__ == "__main__":
    main()
