r"""Sleep-staging datasets for the stage-replacement experiment: real nights with chosen epochs swapped.

  python experiments/make_replacement_sets.py --folds FOLDS/folds.json --real REAL_NIGHTS \
      --generated "NIGHTS/ppg50n1n2_fold{fold}_best/ibi_elgendi_local_fix/night_npz" --output-dir OUT \
      [--arms real gen:Deep gen:REM gen:Deep,REM gen:random0.2 shuffled:Deep shuffled:REM shuffled:random0.2]
  augmentation (doubled training set), for example:
      --output-dir SETS_AUG --arms aug:gen:Deep aug:gen:REM aug:gen:N1,N2 aug:gen:W aug:gen:random0.1 \
                                   aug:gen:random0.2 aug:gen:all

REAL_NIGHTS holds every participant's real night NPZ (night_npz_real of a ppg_nights_to_ibi.py run: the
real PPG through the same per-window PPG -> IBI route). --generated is each fold's night_npz, written from
that fold's generator ({fold} is replaced by the fold number); it must cover the fold's training participants.

For every arm and fold, OUT/<arm>/fold<k>/ gets one NPZ per participant of the fold:
  * the classifier's training participants (folds.json "train"): the real night with the chosen epochs replaced;
  * validation and test participants: the real night, untouched (a symbolic link).
Arms (the label never changes, only the 30-s IBI window):
  real                 nothing replaced (the baseline)
  gen:<stages>         every epoch of these stages (W, N1, N2, Deep, REM; comma separated) -> the generated
                       window of the same epoch (generated with that epoch's stage and event conditions)
  gen:random<f>        a random share f of each night's epochs -> generated
  gen:all              every epoch -> generated: the whole generated night
  shuffled:<...>       the same epochs, replaced by a real window of the same stage from another training
                       participant of the fold: the control with the same seams but real content
  aug:<arm>            augmentation: every training participant keeps the real night <SID>.npz AND gets a second
                       night <SID>__copy.npz, the night the inner arm (gen:..., or real) would give; the training
                       set doubles (run_folds.py trains on both). Validation and test stay single and real.
                       The folder is named aug_<inner name>, e.g. aug_gen_Deep, aug_gen_N1-N2, aug_gen_all.
  aug<s>:<arm>         the same for a random share s of the training participants only (drawn per fold from
                       --seed): aug0.5:gen:all adds a generated night for every second participant, folder
                       aug50_gen_all. The others keep their real night alone.
  aug<k>x:<arm>        k copies per training participant, copy j from the j-th --generated folder
                       (<SID>__copy.npz, <SID>__copy2.npz, ...): aug2x:gen:all with two --generated folders
                       (two nights generated with different seeds) triples the training set, folder
                       aug2x_gen_all. The k folders must differ: the same night twice adds no new data.
  aug:night            the generated night added as it is, as <SID>__copy.npz: for generated nights that do not
                       follow the real night epoch by epoch (scripts/generate_stretched_nights.py: stretched or
                       shortened stage bouts, so another length and other stage labels). Its own stages are the
                       labels. Only as augmentation (aug:, aug<s>:, aug<k>x:); folder aug_night (with --suffix
                       stretch: aug_night_stretch). The manifest counts the copy's epochs as "added".
--generated takes one folder pattern, or several (the first one serves every other arm).
Random epochs are drawn per (fold, participant) from --seed, so gen:random and shuffled:random swap the
same epochs. A replaced NPZ keeps every key and adds `replaced` (1 per replaced 25 Hz sample) and
`replacement` (the arm). OUT/<arm>/fold<k>/manifest.json lists the files and the replaced epochs per stage.
Existing arm folders are never overwritten.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
import shutil
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

EPOCH = 750
STAGE_CODES = dict(W=0, N1=1, N2=2, Deep=3, REM=4)
ALL = ("all",)                                    # gen:all, every epoch of the night


class Augment(float):
    """The share of training participants that get copies (a float, so 0 means none), and how many copies."""

    def __new__(cls, share, copies=1):
        obj = super().__new__(cls, share)
        obj.copies = copies
        return obj
COPY = "__copy"                                   # augmentation: <SID>__copy.npz next to the real <SID>.npz
DEFAULT_ARMS = ("real", "gen:Deep", "gen:REM", "gen:Deep,REM", "gen:random0.2", "shuffled:Deep", "shuffled:REM",
                "shuffled:random0.2")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True, help="folder of real night NPZ files (all participants)")
    parser.add_argument("--generated", nargs="+", required=True,
                        help="folder of a fold's generated night NPZ, with {fold}; several for aug<k>x arms")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    parser.add_argument("--only-folds", type=int, nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--suffix", default=None,
                        help="appended to every arm name (aug:gen:all with --suffix ctx -> aug_gen_all_ctx), to keep "
                             "arms from another generator apart from earlier ones")
    return parser.parse_args(argv)


def parse_arm(spec):
    """(name, source, stages or None, fraction or None, augment): augment is the share of training participants
    that get a copy (0: no augmentation)."""
    head, _, rest = spec.partition(":")
    match = re.fullmatch(r"aug(?:(\d+)x|(\d*\.?\d+))?", head)
    if match and rest:
        copies = int(match.group(1)) if match.group(1) else 1
        share = float(match.group(2)) if match.group(2) else 1.0
        if not 0 < share <= 1 or copies < 1:
            raise ValueError(f"arm {spec!r}: the augmented share must be in (0, 1] and copies >= 1")
        name, source, stages, fraction, inner_aug = parse_arm(rest)
        if inner_aug or source == "shuffled":
            raise ValueError(f"arm {spec!r}: augmentation takes real, night or a gen: arm")
        prefix = f"aug{copies}x" if copies > 1 else ("aug" if share == 1 else f"aug{round(share * 100):g}")
        return f"{prefix}_{name}", source, stages, fraction, Augment(share, copies)
    if spec == "real":
        return "real", None, None, None, 0.0
    if spec == "night":
        return "night", "night", None, None, 0.0
    source, _, what = spec.partition(":")
    if source not in ("gen", "shuffled") or not what:
        raise ValueError(f"arm {spec!r}: use real, gen:<stages|random<f>> or shuffled:<stages|random<f>>")
    if what.startswith("random"):
        fraction = float(what[len("random"):])
        if not 0 < fraction <= 1:
            raise ValueError(f"arm {spec!r}: the random share must be in (0, 1]")
        return f"{source}_random{round(fraction * 100):g}", source, None, fraction, 0.0
    if what == "all":
        if source != "gen":
            raise ValueError(f"arm {spec!r}: all is for gen only")
        return "gen_all", source, ALL, None, 0.0
    stages = what.split(",")
    unknown = [s for s in stages if s not in STAGE_CODES]
    if unknown:
        raise ValueError(f"arm {spec!r}: unknown stages {unknown}; use {sorted(STAGE_CODES)}")
    return f"{source}_{'-'.join(stages)}", source, tuple(stages), None, 0.0


def epoch_stages(night):
    stages = np.asarray(night["stages"]).reshape(-1)
    if stages.size % EPOCH:
        raise ValueError("night stages are not whole 30-s epochs")
    return stages[::EPOCH].astype(np.int64)


def chosen_epochs(stages, wanted, fraction, seed, fold, sid):
    if wanted == ALL:
        return np.arange(stages.size)
    if wanted is not None:
        return np.flatnonzero(np.isin(stages, [STAGE_CODES[s] for s in wanted]))
    rng = np.random.default_rng([seed, fold, zlib.crc32(sid.encode())])
    count = int(round(fraction * stages.size))
    return np.sort(rng.choice(stages.size, size=count, replace=False)) if count else np.zeros(0, np.int64)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def check_whole_night(night, sid):
    """A night file usable on its own: whole 30-s epochs and one stage label per sample."""
    data = np.asarray(night["data"]).reshape(-1)
    stages = np.asarray(night["stages"]).reshape(-1)
    if data.size == 0 or data.size % EPOCH or stages.size != data.size:
        raise ValueError(f"{sid}: generated night is not whole 30-s epochs with one stage per sample")
    if not np.isin(np.unique(stages), list(STAGE_CODES.values())).all():
        raise ValueError(f"{sid}: generated night has stage codes outside {sorted(STAGE_CODES.values())}")


def check_same_night(real, generated, sid):
    for key in ("stages", "epoch_index"):
        if key in real and key in generated and not np.array_equal(real[key], generated[key]):
            raise ValueError(f"{sid}: generated and real nights differ in {key}")
    if real["data"].shape != generated["data"].shape:
        raise ValueError(f"{sid}: generated and real nights differ in length")


def link(source, target):
    try:
        os.symlink(os.path.abspath(source), target)
    except OSError:
        shutil.copy2(source, target)


def copy_name(sid, j):
    return f"{sid}{COPY}.npz" if j == 0 else f"{sid}{COPY}{j + 1}.npz"


def build_fold(fold, arms, real_dir, generated_dirs, output, seed):
    sids = sorted(fold["train"] + fold["val"] + fold["test"])
    missing = [s for s in sids if not (real_dir / f"{s}.npz").is_file()]
    if missing:
        raise SystemExit(f"fold {fold['fold']}: no real night for {missing} in {real_dir}")
    real = {s: load(real_dir / f"{s}.npz") for s in fold["train"]}
    stages = {s: epoch_stages(real[s]) for s in fold["train"]}
    generated = {}
    if any(source in ("gen", "night") for _, source, _, _, _ in arms):
        needed = max(getattr(a[4], "copies", 1) for a in arms if a[1] in ("gen", "night"))
        if needed > len(generated_dirs):
            raise SystemExit(f"{needed} copies need {needed} --generated folders, got {len(generated_dirs)}")
        aligned = any(source == "gen" for _, source, _, _, _ in arms)
        for j, generated_dir in enumerate(generated_dirs[:needed]):
            lost = [s for s in fold["train"] if not (generated_dir / f"{s}.npz").is_file()]
            if lost:
                raise SystemExit(f"fold {fold['fold']}: no generated night for {lost} in {generated_dir}")
            generated[j] = {}
            for s in fold["train"]:
                generated[j][s] = load(generated_dir / f"{s}.npz")
                if aligned:
                    check_same_night(real[s], generated[j][s], s)
                else:
                    check_whole_night(generated[j][s], s)
    pool = {}                                     # stage code -> list of (sid, epoch) of real training windows
    for s in fold["train"]:
        for e, code in enumerate(stages[s]):
            pool.setdefault(int(code), []).append((s, e))
    for name, source, wanted, fraction, augment in arms:
        folder = output / name / f"fold{fold['fold']}"
        folder.mkdir(parents=True)
        manifest = dict(arm=name, source=source, stages=wanted, fraction=fraction, augment=augment,
                        fold=fold["fold"], seed=seed, train=fold["train"], val=fold["val"], test=fold["test"],
                        replaced={})
        for s in fold["val"] + fold["test"]:
            link(real_dir / f"{s}.npz", folder / f"{s}.npz")
        copied = set(fold["train"])
        if 0 < augment < 1:                                                 # a share of the participants only
            pick = np.random.default_rng([seed, fold["fold"], 2])
            copied = set(pick.choice(sorted(fold["train"]), size=int(round(augment * len(fold["train"]))),
                                     replace=False).tolist())
        copies = getattr(augment, "copies", 1)
        for s in fold["train"]:
            if augment:
                link(real_dir / f"{s}.npz", folder / f"{s}.npz")            # the real night stays in training
                if s not in copied:
                    continue
            for j in range(copies):
                target = folder / (copy_name(s, j) if augment else f"{s}.npz")
                if source is None:
                    link(real_dir / f"{s}.npz", target)
                    continue
                if source == "night":                                   # the generated night as it is
                    night = dict(generated[j][s], replacement=np.array(name))
                    np.savez_compressed(target, **night)
                    copy_stages = epoch_stages(night)
                    if j == 0:
                        manifest["replaced"][s] = dict(epochs=0, of=int(stages[s].size), by_stage={})
                    entry = manifest["replaced"][s]
                    entry["epochs"] += int(copy_stages.size)
                    for n, c in STAGE_CODES.items():
                        entry["by_stage"][n] = entry["by_stage"].get(n, 0) + int((copy_stages == c).sum())
                    continue
                epochs = write_night(real, generated.get(j), pool, stages, s, wanted, fraction, seed, fold, source,
                                     name, target)
                if j == 0:
                    by_stage = {n: int(np.isin(stages[s][epochs], [c]).sum()) for n, c in STAGE_CODES.items()}
                    manifest["replaced"][s] = dict(epochs=int(epochs.size) * copies, of=int(stages[s].size),
                                                   by_stage=by_stage)
        total = sum(v["epochs"] for v in manifest["replaced"].values())
        manifest["replaced_share_of_training_epochs"] = (total / sum(stages[s].size for s in fold["train"])
                                                         if fold["train"] else 0.0)
        if augment:
            manifest["copies"] = [copy_name(s, j) for s in fold["train"] if s in copied for j in range(copies)]
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        verb = "added" if source == "night" else "replaced"
        print(f"  {name:22s} fold {fold['fold']}: {total} epochs {verb} "
              f"({manifest['replaced_share_of_training_epochs']:.1%} of the training epochs)"
              + (f", {len(manifest['copies'])} copies added to {len(fold['train'])} real training nights"
                 if augment else ""))


def write_night(real, generated, pool, stages, s, wanted, fraction, seed, fold, source, name, target):
    """The real night of s with the arm's epochs replaced, saved to target; returns the replaced epochs."""
    epochs = chosen_epochs(stages[s], wanted, fraction, seed, fold["fold"], s)
    night = {k: v.copy() for k, v in real[s].items()}
    data = night["data"].reshape(-1, EPOCH)
    mask = np.zeros(data.shape, dtype=np.uint8)
    rng = np.random.default_rng([seed, fold["fold"], zlib.crc32(s.encode()), 1])
    for e in epochs:
        if source == "gen":
            data[e] = generated[s]["data"].reshape(-1, EPOCH)[e]
        else:
            candidates = [c for c in pool[int(stages[s][e])] if c[0] != s] or pool[int(stages[s][e])]
            other, k = candidates[int(rng.integers(len(candidates)))]
            data[e] = real[other]["data"].reshape(-1, EPOCH)[k]
        mask[e] = 1
    night["data"] = data.reshape(real[s]["data"].shape)
    night["replaced"] = mask.reshape(-1)
    night["replacement"] = np.array(name)
    np.savez_compressed(target, **night)
    return epochs


def main(argv=None):
    args = parse_args(argv)
    folds = json.loads(args.folds.read_text(encoding="utf-8"))["folds"]
    arms = [parse_arm(a) for a in args.arms]
    if args.suffix is not None:
        if not re.fullmatch(r"[A-Za-z0-9]+", args.suffix):
            raise SystemExit(f"--suffix {args.suffix!r}: letters and digits only")
        arms = [(f"{a[0]}_{args.suffix}",) + tuple(a[1:]) for a in arms]
    for name, source, _, _, aug in arms:
        k = getattr(aug, "copies", 1)
        if source == "night" and not aug:
            raise SystemExit(f"{name}: a generated night that does not follow the real one is only for augmentation "
                             f"(aug:night)")
        if source in ("gen", "night") and k > 1 and len(set(args.generated[:k])) < k:
            raise SystemExit(f"{name}: needs {k} different --generated folders (the same night twice adds no data)")
    names = [a[0] for a in arms]
    if len(set(names)) != len(names):
        raise SystemExit(f"repeated arms: {names}")
    output = args.output_dir.expanduser().resolve()
    taken = [n for n in names if (output / n).exists()]
    if taken:
        raise SystemExit(f"arm folders exist already, never overwritten: {taken} in {output}")
    real_dir = args.real.expanduser().resolve()
    for fold in folds:
        if args.only_folds is not None and fold["fold"] not in args.only_folds:
            continue
        generated_dirs = [Path(g.format(fold=fold["fold"])).expanduser().resolve() for g in args.generated]
        build_fold(fold, arms, real_dir, generated_dirs, output, args.seed)
    log = output / "arms.json"                                    # one entry per invocation
    runs = json.loads(log.read_text(encoding="utf-8")) if log.is_file() else []
    runs.append(dict(folds=str(args.folds.resolve()), real=str(real_dir),
                     generated=args.generated[0] if len(args.generated) == 1 else args.generated, arms=args.arms,
                     names=names, seed=args.seed, only_folds=args.only_folds))
    log.write_text(json.dumps(runs, indent=1), encoding="utf-8")
    print(f"output: {output}")
    return names


if __name__ == "__main__":
    main()
