r"""Keep only the generated windows a classifier trained on real nights is sure about (entropy filtering).

  1. score (GPU): the scorer arm's seed ensemble (default real: IBI only, trained on the fold's real training
     nights) predicts every generated copy night (<SID>__copy*.npz) of an aug arm, fold by fold, and the fold's
     validation nights (real, participants the scorer never saw) as the reference:
       python experiments/filter_by_confidence.py score --model mambasleepnet --folds FOLDS/folds.json \
           --sets SETS_AUG --arm aug_night_hypno --results RESULTS/mambasleepnet_cw-sqrt_sel-kappa \
           --output SCORES/aug_night_hypno_by_real [--scorer real] [--seeds 0 1 2]
     Writes SCORES/fold<k>/<copy>.npz (labels, probs per epoch) and SCORES/scores.json, and prints per class the
     share of epochs the scorer gets right, their mean normalised entropy H = -sum p log p / log(classes) (0: sure,
     1: uniform), and the share kept for several --max-entropy values, generated beside real.
  2. filter (CPU): a new arm SETS_AUG/<arm>_<suffix>: the real nights linked, every copy night written again with
     the stage of each rejected epoch set to -1 (no label: the loss ignores it, the class weights do not count it,
     the window stays in the night as context). An epoch of a --stages class is kept when the scorer's most
     probable class is its label and H <= --max-entropy; epochs of other classes are kept as they are.
       python experiments/filter_by_confidence.py filter --folds FOLDS/folds.json --sets SETS_AUG \
           --arm aug_night_hypno --scores SCORES/aug_night_hypno_by_real --max-entropy 0.8 --suffix filt08 \
           [--stages W Light Deep REM]
     Every fold's scores are checked before anything is written; existing folders are never overwritten.
Then train the new arm as any other (run_folds.py --sets SETS_AUG --arms <arm>_<suffix>).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np

EPOCH = 750
CLASSES = ("W", "Light", "Deep", "REM")
STAGE_TO_CLASS = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3}         # as data_setup.SSDataset.remap_labels (4 classes)
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score", help="predict the copies with the scorer (GPU)")
    s.add_argument("--model", required=True)
    s.add_argument("--folds", type=Path, required=True)
    s.add_argument("--sets", type=Path, required=True, help="the aug sets folder (SETS_AUG)")
    s.add_argument("--arm", required=True, help="an aug arm in --sets, e.g. aug_night_hypno")
    s.add_argument("--results", type=Path, required=True, help="the run folder of the scorer's checkpoints")
    s.add_argument("--scorer", default="real", help="arm whose checkpoints score (default real)")
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--device", default=None)
    f = sub.add_parser("filter", help="write the filtered arm (CPU)")
    f.add_argument("--folds", type=Path, required=True)
    f.add_argument("--sets", type=Path, required=True)
    f.add_argument("--arm", required=True)
    f.add_argument("--scores", type=Path, required=True)
    f.add_argument("--max-entropy", type=float, required=True, help="normalised entropy, 0..1 (1: correct only)")
    f.add_argument("--stages", nargs="+", choices=CLASSES, default=list(CLASSES), help="classes filtered")
    f.add_argument("--suffix", required=True, help="letters and digits; the new arm is <arm>_<suffix>")
    args = parser.parse_args(argv)
    if args.command == "filter":
        if not re.fullmatch(r"[A-Za-z0-9]+", args.suffix):
            parser.error("--suffix: letters and digits only")
        if not 0 < args.max_entropy <= 1:
            parser.error("--max-entropy must be in (0, 1]")
    return args


def entropy(probs):
    """Normalised entropy per row: 0 (one class certain) .. 1 (uniform)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return -(p * np.log(p)).sum(axis=1) / np.log(p.shape[1])


def copies_of(folder, fold):
    return [p.stem for s in fold["train"] for p in sorted(Path(folder).glob(f"{s}__copy*.npz"))]


class Tally:
    """Per class: entropies and whether the scorer was right."""

    def __init__(self):
        self.h = {c: [] for c in range(len(CLASSES))}
        self.ok = {c: [] for c in range(len(CLASSES))}

    def add(self, labels, probs):
        labels = np.asarray(labels, dtype=int)
        h, pred = entropy(probs), np.argmax(probs, axis=1)
        for c in self.h:
            m = labels == c
            self.h[c].append(h[m])
            self.ok[c].append(pred[m] == c)

    def summary(self):
        out = {}
        for c, name in enumerate(CLASSES):
            h = np.concatenate(self.h[c]) if self.h[c] else np.zeros(0)
            ok = np.concatenate(self.ok[c]) if self.ok[c] else np.zeros(0, bool)
            out[name] = dict(epochs=int(h.size), correct=float(ok.mean()) if h.size else None,
                             mean_entropy=float(h.mean()) if h.size else None,
                             kept={f"{t:g}": float((ok & (h <= t)).mean()) if h.size else None for t in THRESHOLDS})
        return out


_MODULES = {}


def make_predictor(args, folds, index):
    """predict(folder, sids) -> {sid: (labels, probs)}: the scorer's seeds for folds[index], probabilities averaged."""
    import torch

    import ensemble_eval as ee
    import run_folds as rf

    if not _MODULES:
        _MODULES["modules"] = rf.import_modeling()
    config, data_setup, engine = _MODULES["modules"]
    names = rf.class_names(data_setup)
    params = getattr(config, rf.MODELS[args.model]).to_dict()
    params["num_classes"] = len(names)
    if "output_size" in params:
        params["output_size"] = len(names)
    first = sorted((args.results / args.scorer).glob("seed*/results.json"))
    settings = json.loads(first[0].read_text(encoding="utf-8"))["settings"] if first else {}
    params.update(settings.get("model", {}))
    rf.use_inputs(settings.get("inputs"))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models = []
    for seed in args.seeds:
        path = args.results / args.scorer / f"seed{seed}" / f"{args.model}_fold{index + 1}.pt"
        if not path.is_file():
            raise SystemExit(f"scorer checkpoint missing: {path}")
        model, _ = engine.setup_model_and_optimizer(model_name=args.model, model_params=params, device=device,
                                                    saved_model_path=None, learning_rate=1e-3, weight_decay=1e-4,
                                                    freeze_layers=False)
        model.load_state_dict(torch.load(path, map_location=device))
        models.append(model)

    def predict(folder, sids):
        runs = [ee.predict_nights(m, engine, data_setup, folder, sids, device) for m in models]
        return {s: (runs[0][s][0], np.mean([r[s][1] for r in runs], axis=0)) for s in sids}

    return predict


def table(title, generated, real):
    keys = [f"{t:g}" for t in THRESHOLDS]
    print(f"\n== {title}")
    print(f"{'class':6s} {'source':10s} {'epochs':>8s} {'correct':>8s} {'mean H':>7s}   kept (correct, H <= t):"
          + "".join(f"{'t=' + k:>8s}" for k in keys))
    for name in CLASSES:
        for label, s in (("generated", generated[name]), ("real val", real[name])):
            if not s["epochs"]:
                continue
            print(f"{name:6s} {label:10s} {s['epochs']:8d} {s['correct']:8.1%} {s['mean_entropy']:7.2f}   "
                  + " " * 23 + "".join(f"{s['kept'][k]:8.1%}" for k in keys))


def score(args):
    folds = json.loads(args.folds.read_text(encoding="utf-8"))["folds"]
    source = args.sets / args.arm
    if not source.is_dir():
        raise SystemExit(f"no arm {source}")
    if args.output.exists():
        raise SystemExit(f"never overwritten: {args.output}")
    for fold in folds:
        if not copies_of(source / f"fold{fold['fold']}", fold):
            raise SystemExit(f"fold {fold['fold']}: no <SID>__copy nights in {source}")
    args.output.mkdir(parents=True)
    generated, real = Tally(), Tally()
    for i, fold in enumerate(folds):
        folder = source / f"fold{fold['fold']}"
        predict = make_predictor(args, folds, i)
        target = args.output / f"fold{fold['fold']}"
        target.mkdir()
        copies = copies_of(folder, fold)
        for sid, (labels, probs) in predict(folder, copies).items():
            np.savez_compressed(target / f"{sid}.npz", labels=np.asarray(labels, dtype=np.int8),
                                probs=np.asarray(probs, dtype=np.float32))
            generated.add(labels, probs)
        for labels, probs in predict(folder, fold["val"]).values():
            real.add(labels, probs)
        print(f"fold {fold['fold']}: {len(copies)} copy nights scored", flush=True)
    result = dict(arm=args.arm, sets=str(args.sets.resolve()), scorer=args.scorer, seeds=args.seeds,
                  results=str(args.results.resolve()), generated=generated.summary(), real_validation=real.summary())
    (args.output / "scores.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    table(f"scorer {args.scorer} (seeds {' '.join(map(str, args.seeds))}) on the copies of {args.arm} (generated) and "
          "on the validation nights (real, unseen)", result["generated"], result["real_validation"])
    print(f"\nwritten: {args.output}")
    return result


def epoch_labels(stages, epochs):
    codes = np.asarray(stages).reshape(-1)[: epochs * EPOCH][::EPOCH]
    return np.array([STAGE_TO_CLASS.get(int(c), -1) for c in codes])


def filter_arm(args):
    folds = json.loads(args.folds.read_text(encoding="utf-8"))["folds"]
    source = args.sets / args.arm
    name = f"{args.arm}_{args.suffix}"
    target = args.sets / name
    if target.exists():
        raise SystemExit(f"never overwritten: {target}")
    info = json.loads((args.scores / "scores.json").read_text(encoding="utf-8"))
    if info.get("arm") != args.arm:
        raise SystemExit(f"{args.scores} scored {info.get('arm')}, not {args.arm}")
    filtered = {CLASSES.index(s) for s in args.stages}
    plans = []
    for fold in folds:
        folder = source / f"fold{fold['fold']}"
        copies = copies_of(folder, fold)
        lost = [c for c in copies if not (args.scores / f"fold{fold['fold']}" / f"{c}.npz").is_file()]
        if not copies or lost:
            raise SystemExit(f"fold {fold['fold']}: " + (f"no scores for {lost[:3]}" if lost else "no copy nights"))
        plans.append((fold, folder, copies))
    report = {}
    for fold, folder, copies in plans:
        out = target / f"fold{fold['fold']}"
        out.mkdir(parents=True)
        counts = {c: dict(epochs=0, kept=0) for c in CLASSES}
        for path in sorted(folder.glob("*.npz")):
            if path.stem not in copies:
                os.symlink(path.resolve(), out / path.name)
                continue
            with np.load(path, allow_pickle=True) as z:
                night = {k: z[k] for k in z.files}
            with np.load(args.scores / f"fold{fold['fold']}" / f"{path.stem}.npz") as z:
                labels, probs = z["labels"].astype(int), z["probs"]
            if not np.array_equal(epoch_labels(night["stages"], labels.size), labels):
                raise SystemExit(f"{path}: its stages differ from the scored labels")
            h, pred = entropy(probs), np.argmax(probs, axis=1)
            drop = np.isin(labels, list(filtered)) & ~((pred == labels) & (h <= args.max_entropy))
            for c, cname in enumerate(CLASSES):
                m = labels == c
                counts[cname]["epochs"] += int(m.sum())
                counts[cname]["kept"] += int((m & ~drop).sum())
            stages = np.asarray(night["stages"]).copy()
            if stages.dtype.kind == "u":
                stages = stages.astype(np.int16)
            for e in np.flatnonzero(drop):
                stages[e * EPOCH:(e + 1) * EPOCH] = -1
            night["stages"] = stages
            night["confidence_filter"] = np.array(json.dumps(dict(scores=str(args.scores), max_entropy=args.max_entropy,
                                                                  stages=args.stages)))
            np.savez_compressed(out / path.name, **night)
        if (folder / "manifest.json").is_file():
            (out / "source_manifest.json").write_text((folder / "manifest.json").read_text(encoding="utf-8"),
                                                      encoding="utf-8")
        report[f"fold{fold['fold']}"] = counts
        kept = sum(v["kept"] for v in counts.values()) / max(1, sum(v["epochs"] for v in counts.values()))
        print(f"fold {fold['fold']}: {len(copies)} copy nights, {kept:.1%} of their epochs keep a label; "
              + ", ".join(f"{c} {v['kept']}/{v['epochs']}" for c, v in counts.items()))
    (target / "filter.json").write_text(json.dumps(dict(source=str(source), scores=str(args.scores),
                                                        max_entropy=args.max_entropy, stages=args.stages,
                                                        folds=report), indent=1), encoding="utf-8")
    print(f"written: {target}")
    return report


def main(argv=None):
    args = parse_args(argv)
    return score(args) if args.command == "score" else filter_arm(args)


if __name__ == "__main__":
    main()
