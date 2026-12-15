r"""Train and test a sleep-staging model on our fixed participant folds: DREAMT only, from scratch, per arm and seed.

  python experiments/run_folds.py --model mambasleepnet --folds FOLDS/folds.json --sets SETS --output-dir RESULTS \
      [--arms real gen_Deep ...] [--seeds 0 1 2] [--epochs N] [--patience N] [--class-weights sqrt] [--select kappa]

--model is one of watchsleepnet, insightsleepnet, sleepconvnet, sleepppgnet, mambasleepnet; its settings come
from modeling/config.py (<Model>Config). MambaSleepNet is the CNN + bidirectional Mamba with only a classifier
(no contrastive learning) and needs mamba_ssm with CUDA. Every model trains with cross-entropy.
--class-weights sqrt|inverse weights that cross-entropy per class, from each fold's training labels: weight of
class k proportional to f_k^-1/2 (sqrt) or f_k^-1 (inverse), f_k its share of the fold's training epochs,
scaled so that the mean weight over the training epochs is 1 (the validation loss uses the same weights).
--select picks each fold's checkpoint and drives early stopping: kappa-and-loss (default, the engine's rule) keeps
a checkpoint only when validation kappa rises and validation loss falls at the same epoch, so a fold whose loss never
goes below its first epochs can end on an untrained model that predicts one class; kappa uses validation kappa only.

SETS is the output of experiments/make_replacement_sets.py: SETS/<arm>/fold<k>/<SID>.npz, where the training
participants carry the arm's replaced windows and validation and test participants are real. An augmentation arm
(aug_...) also holds <SID>__copy.npz for every training participant: both nights go into training. For every arm
and seed, the five folds go through this repository's engine.train_cross_validate (its optimizer, early
stopping on validation kappa and loss, checkpoints) with our folds instead of a random KFold. Labels are those
of data_setup.SSDataset: W, Light, Deep, REM. Then every fold's best checkpoint predicts each test
participant, and we score:
  per fold and pooled over the five test folds: accuracy, Cohen's kappa, macro F1, F1 per class, confusion
  matrix; per test participant: accuracy and kappa.
Output: RESULTS/<run>/<arm>/seed<s>/ (checkpoints, results.json, per_fold.csv, per_participant.csv) and,
over all finished runs, RESULTS/<run>/summary.csv and summary.json: mean and SD over seeds of the pooled
metrics and the difference to the "real" arm per seed (same seeds, same folds, same weighting). <run> is the
model, then _cw-<scheme> with class weights and _sel-kappa with --select kappa (so runs with different settings
never mix). A finished run is not repeated, and a run stopped part way (e.g. at a debugjob's time limit) goes on
from its first unfinished fold when started again with the same command: each fold that finished training leaves
<model>_fold<k>.pt.done next to its checkpoint, with the random-number state, so the rest runs as it would have
without the stop (up to GPU nondeterminism). --check loads one batch of every loader of the first arm and runs the model on it (no training).

Wrist acceleration as extra input (MambaSleepNet only): --inputs ibi+acc (IBI plus two ACC channels, activity and
arm angle, see modeling/acc_inputs.py) or --inputs acc (the ACC channels alone), with --acc DIR the folder of
dataset-generation-ppg50/scripts/extract_acc.py files. Every night (generated copies too) gets the ACC of its
participant at its own epoch_index. The arm's result name gets _acc or _acconly, next to the IBI-only runs.

Shorter inputs: --chunk-epochs L cuts every night (training, validation and test) into chunks of L consecutive
30-s epochs, the last one shorter, so the model sees at most L epochs of context: 1 = one 30-s window alone,
120 = 1 h, 480 = 4 h (whole nights: leave it out). Training chunks without any scored epoch are dropped; a test
night is predicted chunk by chunk and put back together in order, so every metric is over the same epochs as with
whole nights. With no --batch-size a batch holds BATCH_SIZE x 750 / L chunks (DREAMT nights average about 750
epochs), so every optimizer step sees about as many 30-s windows as with whole nights, but at most 4096 chunks: the
Mamba scan keeps a state per sequence, so 24,000 one-epoch sequences need about 6 GB per layer and direction (out of
memory, and the engine then skips the batch and goes on). Nights are read once and
kept in memory (no loader workers). The arm's result name gets _chunk<L>. ensemble_eval.py, confusion_by_ahi.py
and filter_by_confidence.py read L from results.json and predict the same way.

Two ways to use the generated nights of an augmentation arm differently (the result folder gets the arm's name
plus a tag, so these runs sit next to the plain ones and are compared with "real" in the same summary):
  --generated-weight W   every <SID>__copy* night counts W in the training loss (real nights 1): the mean over
                         the training steps of w_night * w_class * cross-entropy; tag _gw<W>.
  --finetune-real        after training as usual, train each fold again from its checkpoint on the real training
                         nights only (learning rate times --finetune-lr-scale, same early stopping and checkpoint
                         rule), then keep whichever of the two checkpoints has the higher validation kappa (recorded
                         per fold); tag _ft.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

TASK = "sleep_staging"
DATASET = "dreamt_pibi"
ROOT = Path(__file__).resolve().parents[1]
CHANNELS = {"ibi": ("ibi",), "ibi+acc": ("ibi", "activity", "angle"), "acc": ("activity", "angle")}
MODELS = dict(watchsleepnet="WatchSleepNetConfig", insightsleepnet="InsightSleepNetConfig",
              sleepconvnet="SleepConvNetConfig", sleepppgnet="SleepPPGNetConfig", mambasleepnet="MambaSleepNetConfig")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--sets", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arms", nargs="*", default=None, help="default: every arm folder in --sets")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=None, help="default: the config's NUM_EPOCHS")
    parser.add_argument("--patience", type=int, default=None, help="default: the config's PATIENCE")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--class-weights", choices=["none", "sqrt", "inverse"], default="none",
                        help="per-class cross-entropy weights from each fold's training labels (default none)")
    parser.add_argument("--select", choices=["kappa-and-loss", "kappa"], default="kappa-and-loss",
                        help="checkpoint and early-stopping rule per fold (default kappa-and-loss, the engine's)")
    parser.add_argument("--generated-weight", type=float, default=None,
                        help="loss weight of the generated (<SID>__copy*) training nights, real nights 1")
    parser.add_argument("--finetune-real", action="store_true",
                        help="then fine-tune each fold on its real training nights only")
    parser.add_argument("--finetune-lr-scale", type=float, default=0.1,
                        help="fine-tuning learning rate = learning rate times this (default 0.1)")
    parser.add_argument("--inputs", choices=["ibi", "ibi+acc", "acc"], default="ibi",
                        help="model input channels (default ibi); ibi+acc and acc need --acc, MambaSleepNet only")
    parser.add_argument("--acc", type=Path, default=None, help="folder of extract_acc.py files (<SID>.npz)")
    parser.add_argument("--chunk-epochs", type=int, default=None,
                        help="cut every night into chunks of this many 30-s epochs (1 = 30 s, 120 = 1 h, 480 = 4 h)")
    parser.add_argument("--model-params", default=None, help="JSON overriding model constructor fields (tests)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--quiet", action="store_true", help="hide the engine's own printing")
    return parser.parse_args(argv)


def import_modeling():
    modeling = ROOT / "modeling"
    if str(modeling) not in sys.path:
        sys.path.insert(0, str(modeling))
    import config
    import data_setup
    import engine
    return config, data_setup, engine


def class_names(data_setup):
    codes = np.array([0, 1, 2, 3, 4])
    mapped = data_setup.SSDataset.remap_labels(object.__new__(data_setup.SSDataset), codes, TASK)
    count = int(np.max(mapped)) + 1
    names = {}
    for code, label in zip(("W", "N1", "N2", "N3", "REM"), mapped):
        names.setdefault(int(label), []).append(code)
    readable = {("W",): "W", ("N1", "N2"): "Light", ("N3",): "Deep", ("REM",): "REM", ("N1", "N2", "N3"): "NREM"}
    return [readable.get(tuple(names.get(k, [])), "+".join(names.get(k, [str(k)]))) for k in range(count)]


SELECTION = {"kappa-and-loss": (("val_kappa", "val_loss"), ("max", "min")), "kappa": (("val_kappa",), ("max",))}


def arm_tag(args):
    """What --generated-weight, --finetune-real and --inputs add to an arm's result name."""
    tag = f"_gw{args.generated_weight:g}" if args.generated_weight is not None else ""
    tag += "_ft" if args.finetune_real else ""
    tag += INPUT_TAGS[getattr(args, "inputs", "ibi")]
    chunk = getattr(args, "chunk_epochs", None)
    return tag + (f"_chunk{chunk}" if chunk else "")


INPUT_TAGS = {"ibi": "", "ibi+acc": "_acc", "acc": "_acconly"}
# what loader() feeds the model; set by main() or from results.json (chunk_epochs None: whole nights)
INPUTS = dict(inputs="ibi", acc_dir=None, chunk_epochs=None)
NIGHT_EPOCHS = 750                              # a DREAMT night's mean length in epochs (for the chunk batch size)
MAX_CHUNK_BATCH = 4096                          # the Mamba scan's memory grows with the number of sequences


def chunk_batch(batch, chunk_epochs):
    """Default chunks per batch: about as many 30-s windows as `batch` whole nights, at most MAX_CHUNK_BATCH."""
    return max(1, min(MAX_CHUNK_BATCH, round(batch * NIGHT_EPOCHS / chunk_epochs)))


def use_inputs(spec):
    """Set the input channels and chunk length of every later loader() from a results.json settings["inputs"]
    (None: IBI only, whole nights)."""
    spec = spec or {}
    INPUTS.update(inputs=spec.get("inputs", "ibi"), acc_dir=spec.get("acc_dir"), chunk_epochs=spec.get("chunk_epochs"))
    if INPUTS["inputs"] != "ibi" and not INPUTS["acc_dir"]:
        raise SystemExit(f"inputs {INPUTS['inputs']} need an ACC folder")
    if INPUTS["chunk_epochs"] is not None and int(INPUTS["chunk_epochs"]) < 1:
        raise SystemExit(f"chunk_epochs must be 1 or more, got {INPUTS['chunk_epochs']}")
    return dict(INPUTS)


def run_name(args):
    name = args.model if args.class_weights == "none" else f"{args.model}_cw-{args.class_weights}"
    return name if args.select == "kappa-and-loss" else f"{name}_sel-{args.select}"


def class_weights(labels, n_classes, scheme):
    """(weights, counts): weight_k ~ share_k^-1/2 (sqrt) or share_k^-1 (inverse), mean 1 over the labels."""
    labels = np.asarray(labels, dtype=int)
    counts = np.bincount(labels[labels >= 0], minlength=n_classes)[:n_classes].astype(float)
    share = counts / counts.sum()
    power = dict(sqrt=0.5, inverse=1.0)[scheme]
    raw = np.where(counts > 0, np.power(np.where(share > 0, share, 1.0), -power), 0.0)
    return raw / float(np.sum(share * raw)), counts.astype(int)


def fold_losses(loaders, n_classes, scheme, device):
    """One weighted cross-entropy per fold, from the labels of that fold's training nights."""
    import torch

    losses, info = [], []
    for train_loader, _, _ in loaders:
        dataset = train_loader.dataset
        labels = np.concatenate([np.asarray(dataset[i][1]).reshape(-1) for i in range(len(dataset))])
        weights, counts = class_weights(labels, n_classes, scheme)
        losses.append(torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device),
                                                ignore_index=-1))
        info.append(dict(weights=[round(float(w), 4) for w in weights], training_epochs=counts.tolist()))
    return losses, info


def set_seed(seed):
    import torch

    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def training_ids(folder, fold):
    """The fold's training nights in an arm folder: every training participant, plus <SID>__copy, <SID>__copy2, ...
    where there."""
    copies = [p.stem for s in fold["train"] for p in sorted(Path(folder).glob(f"{s}__copy*.npz"))]
    return list(fold["train"]) + copies


class NightWeights:
    """A night dataset whose items also carry the night's loss weight (the engine's fifth batch item)."""

    def __init__(self, base, weights):
        self.base, self.weights = base, list(weights)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        return (*self.base[i], self.weights[i])

    @staticmethod
    def collate(batch):
        import torch
        import data_setup

        x, y, lengths, ahis = data_setup.SSDataset.collate_fn([item[:4] for item in batch])
        return x, y, lengths, ahis, torch.tensor([item[4] for item in batch], dtype=torch.float32)


_NIGHTS = {}           # (night file, inputs, ACC folder) -> (x, y, epochs, ahi): read once per process when chunking


class NightChunks:
    """The nights of an SSDataset cut into chunks of `epochs` consecutive 30-s epochs, in night order (the last
    chunk of a night shorter). Items are (x, y, length, ahi), plus the night's loss weight when `weights` are given.
    labelled_only drops chunks without any scored epoch (training)."""

    def __init__(self, nights, epochs, weights=None, labelled_only=False):
        if int(epochs) < 1:
            raise ValueError("chunks need at least one epoch")
        self.epochs, self.weights = int(epochs), None if weights is None else list(weights)
        self.items, self.index = [], []
        for i, path in enumerate(nights.files):
            key = (str(Path(path).resolve()), nights.inputs, nights.acc_dir)
            if key not in _NIGHTS:
                _NIGHTS[key] = nights[i][:4]
            x, y, n, ahi = _NIGHTS[key]
            self.items.append((x, y, int(n), ahi))
            for start in range(0, int(n), self.epochs):
                if labelled_only and not bool((y[start:start + self.epochs] >= 0).any()):
                    continue
                self.index.append((i, start))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, start = self.index[k]
        x, y, n, ahi = self.items[i]
        stop = min(start + self.epochs, n)
        item = (x[start:stop], y[start:stop], stop - start, ahi)
        return item if self.weights is None else (*item, self.weights[i])


def loader(data_setup, folder, sids, batch_size, shuffle, workers, generated_weight=None):
    from torch.utils.data import DataLoader

    dataset = data_setup.SSDataset(dir=Path(folder), dataset=DATASET, file_list=[f"{s}.npz" for s in sids], task=TASK,
                                   inputs=INPUTS["inputs"], acc_dir=INPUTS["acc_dir"])
    collate = data_setup.SSDataset.collate_fn
    if INPUTS["chunk_epochs"]:
        weights = None if generated_weight is None else [generated_weight if "__copy" in s else 1.0 for s in sids]
        dataset = NightChunks(dataset, INPUTS["chunk_epochs"], weights, labelled_only=shuffle)
        if weights is not None:
            collate = NightWeights.collate
        if not shuffle and len(sids) == 1:              # one night (testing): all its chunks in one batch, in order
            batch_size = max(batch_size, len(dataset))
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, collate_fn=collate)
    if generated_weight is not None:
        dataset = NightWeights(dataset, [generated_weight if "__copy" in s else 1.0 for s in sids])
        collate = NightWeights.collate
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers, collate_fn=collate)


def scores(true, pred, n_classes):
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

    true, pred = np.asarray(true, dtype=int), np.asarray(pred, dtype=int)
    keep = true >= 0
    true, pred = true[keep], pred[keep]
    labels = list(range(n_classes))
    if true.size == 0:
        return dict(epochs=0)
    return dict(epochs=int(true.size), accuracy=float(accuracy_score(true, pred)),
                kappa=float(cohen_kappa_score(true, pred, labels=labels)),
                macro_f1=float(f1_score(true, pred, labels=labels, average="macro", zero_division=0)),
                f1=[float(v) for v in f1_score(true, pred, labels=labels, average=None, zero_division=0)],
                confusion=confusion_matrix(true, pred, labels=labels).tolist())


def run_one(arm, seed, folds, args, modules, names, model_params):
    import torch

    config, data_setup, engine = modules
    name = arm + arm_tag(args)
    output = args.output_dir / run_name(args) / name / f"seed{seed}"
    if (output / "results.json").is_file():
        print(f"{name} seed {seed}: finished before, kept")
        return json.loads((output / "results.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    batch = args.batch_size or model_params.get("BATCH_SIZE", 16)
    if INPUTS["chunk_epochs"] and not args.batch_size:     # about as many 30-s windows per step as whole nights
        batch = chunk_batch(batch, INPUTS["chunk_epochs"])
    set_seed(seed)
    folders = [args.sets / arm / f"fold{f['fold']}" for f in folds]
    loaders = [(loader(data_setup, d, training_ids(d, f), batch, True, args.num_workers, args.generated_weight),
                loader(data_setup, d, f["val"], batch, False, args.num_workers),
                loader(data_setup, d, f["test"], batch, False, args.num_workers)) for d, f in zip(folders, folds)]
    lr = model_params.get("LEARNING_RATE", 1e-3)
    wd = model_params.get("WEIGHT_DECAY", 1e-4)
    loss_fn = model_params.get("LOSS_FN") or torch.nn.CrossEntropyLoss(ignore_index=-1)
    weighting = None
    if args.class_weights != "none":
        loss_fn, weighting = fold_losses(loaders, len(names), args.class_weights, device)
        for f, w in zip(folds, weighting):
            print(f"{arm} seed {seed} fold {f['fold']}: class weights "
                  + ", ".join(f"{n} {v:.2f}" for n, v in zip(names, w["weights"])))
    checkpoint = str(output / f"{args.model}.pt")
    quiet = contextlib.redirect_stdout(io.StringIO()) if args.quiet else contextlib.nullcontext()
    with quiet:
        engine.train_cross_validate(model_name=args.model, model_params=model_params, dataloader_folds=loaders,
                                    saved_model_path=None, learning_rate=lr, weight_decay=wd, loss_fn=loss_fn,
                                    num_epochs=args.epochs or model_params.get("NUM_EPOCHS", 100),
                                    patience=args.patience or model_params.get("PATIENCE", 10), device=device,
                                    monitor_metrics=SELECTION[args.select][0], monitor_modes=SELECTION[args.select][1],
                                    checkpoint_path=checkpoint, freeze_layers=False, resume=True)
    finetuned = (finetune_real(arm, seed, folds, folders, loaders, loss_fn, args, modules, model_params, batch, output,
                               checkpoint, lr, wd, quiet) if args.finetune_real else {})
    per_fold, per_participant, pooled_true, pooled_pred = [], [], [], []
    for k, (fold, folder) in enumerate(zip(folds, folders), start=1):
        path = finetuned[k]["path"] if finetuned else checkpoint.replace(".pt", f"_fold{k}.pt")
        model, _ = engine.setup_model_and_optimizer(model_name=args.model, model_params=model_params,
                                                    device=device, saved_model_path=None, learning_rate=lr,
                                                    weight_decay=wd, freeze_layers=False)
        if os.path.exists(path):
            model.load_state_dict(torch.load(path, map_location=device))
        fold_true, fold_pred = [], []
        for sid in fold["test"]:
            true, pred, _, _ = engine.test_step(model, loader(data_setup, folder, [sid], 1, False, 0), device, task=TASK)
            s = scores(true, pred, len(names))
            per_participant.append(dict(fold=fold["fold"], subject=sid, epochs=s["epochs"], accuracy=s.get("accuracy"),
                                        kappa=s.get("kappa")))
            fold_true.extend(true)
            fold_pred.extend(pred)
        extra = dict(finetune={k2: v for k2, v in finetuned[k].items() if k2 != "path"}) if finetuned else {}
        per_fold.append(dict(fold=fold["fold"], checkpoint_found=os.path.exists(path),
                             training_nights=len(training_ids(folder, fold)), **extra,
                             **scores(fold_true, fold_pred, len(names))))
        pooled_true.extend(fold_true)
        pooled_pred.extend(fold_pred)
    result = dict(model=args.model, arm=name, data_arm=arm, seed=seed, classes=names,
                  pooled=scores(pooled_true, pooled_pred, len(names)),
                  per_fold=per_fold, settings=dict(batch_size=batch, learning_rate=lr, weight_decay=wd,
                  class_weights=dict(scheme=args.class_weights, folds=weighting), selection=args.select,
                  generated_weight=args.generated_weight,
                  finetune_real=dict(lr_scale=args.finetune_lr_scale) if args.finetune_real else None,
                  inputs=dict(INPUTS, channels=list(CHANNELS[INPUTS["inputs"]])),
                  epochs=args.epochs or model_params.get("NUM_EPOCHS"), patience=args.patience or model_params.get("PATIENCE"),
                  model={k: v for k, v in model_params.items() if isinstance(v, (int, float, str, bool))}))
    with (output / "per_fold.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fold", "epochs", "accuracy", "kappa", "macro_f1"] + [f"f1_{n}" for n in names])
        for row in per_fold:
            writer.writerow([row["fold"], row["epochs"], row.get("accuracy"), row.get("kappa"), row.get("macro_f1")]
                            + list(row.get("f1", [None] * len(names))))
    with (output / "per_participant.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["fold", "subject", "epochs", "accuracy", "kappa"])
        writer.writeheader()
        writer.writerows(per_participant)
    (output / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    p = result["pooled"]
    print(f"{run_name(args)} {name} seed {seed}: accuracy {p['accuracy']:.3f}, kappa {p['kappa']:.3f}, macro F1 {p['macro_f1']:.3f}, "
          + ", ".join(f"F1 {n} {v:.3f}" for n, v in zip(names, p["f1"])))
    return result


def finetune_real(arm, seed, folds, folders, loaders, loss_fn, args, modules, model_params, batch, output,
                  checkpoint, lr, wd, quiet):
    """Per fold: train again from the fold's checkpoint on its real training nights only; keep the checkpoint
    (first or fine-tuned) with the higher validation kappa. Returns {k: dict(path, kept, val kappas)}."""
    import torch

    _, data_setup, engine = modules
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = {}
    for k, (fold, folder, (_, val_loader, test_loader)) in enumerate(zip(folds, folders, loaders), start=1):
        first = checkpoint.replace(".pt", f"_fold{k}.pt")
        fold_loss = loss_fn[k - 1] if isinstance(loss_fn, (list, tuple)) else loss_fn
        real_loader = loader(data_setup, folder, fold["train"], batch, True, args.num_workers)
        base = str(output / f"{args.model}_finetune{k}.pt")
        with quiet:
            engine.train_cross_validate(model_name=args.model, model_params=model_params,
                                        dataloader_folds=[(real_loader, val_loader, test_loader)],
                                        saved_model_path=first if os.path.exists(first) else None,
                                        learning_rate=lr * args.finetune_lr_scale, weight_decay=wd, loss_fn=fold_loss,
                                        num_epochs=args.epochs or model_params.get("NUM_EPOCHS", 100),
                                        patience=args.patience or model_params.get("PATIENCE", 10), device=device,
                                        monitor_metrics=SELECTION[args.select][0],
                                        monitor_modes=SELECTION[args.select][1], checkpoint_path=base,
                                        freeze_layers=False)
        second = base.replace(".pt", "_fold1.pt")
        kappas = {}
        for label, path in (("first", first), ("finetuned", second)):
            if os.path.exists(path):
                model, _ = engine.setup_model_and_optimizer(model_name=args.model, model_params=model_params,
                                                            device=device, saved_model_path=None, learning_rate=lr,
                                                            weight_decay=wd, freeze_layers=False)
                model.load_state_dict(torch.load(path, map_location=device))
                with quiet:
                    kappas[label] = float(engine.validate_step(model, val_loader, fold_loss, device, task=TASK)[3])
        kept = "finetuned" if kappas.get("finetuned", -2.0) > kappas.get("first", -2.0) else "first"
        out[k] = dict(path=second if kept == "finetuned" else first, kept=kept,
                      val_kappa_first=kappas.get("first"), val_kappa_finetuned=kappas.get("finetuned"))
        print(f"{arm} seed {seed} fold {fold['fold']}: validation kappa {kappas.get('first', float('nan')):.3f} -> "
              f"{kappas.get('finetuned', float('nan')):.3f} after fine-tuning on real nights, kept {kept}")
    return out


def summarize(output_dir, names):
    runs = {}
    for path in sorted(output_dir.glob("*/seed*/results.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        runs.setdefault(r["arm"], {})[r["seed"]] = r
    metrics = ["accuracy", "kappa", "macro_f1"] + [f"f1_{n}" for n in names]

    def value(r, m):
        p = r["pooled"]
        return p["f1"][names.index(m[3:])] if m.startswith("f1_") else p[m]

    rows, summary = [], {}
    for arm, seeds in runs.items():
        entry = dict(seeds=sorted(seeds))
        for m in metrics:
            values = np.array([value(seeds[s], m) for s in sorted(seeds)])
            entry[m] = dict(mean=float(values.mean()), sd=float(values.std(ddof=1)) if values.size > 1 else 0.0)
            if arm != "real" and "real" in runs:
                common = sorted(set(seeds) & set(runs["real"]))
                if common:
                    diff = np.array([value(seeds[s], m) - value(runs["real"][s], m) for s in common])
                    entry[m].update(diff_vs_real_mean=float(diff.mean()),
                                    diff_vs_real_sd=float(diff.std(ddof=1)) if diff.size > 1 else 0.0)
        summary[arm] = entry
        rows.append([arm, len(seeds)] + [f"{entry[m]['mean']:.4f} ± {entry[m]['sd']:.4f}" for m in metrics]
                    + [f"{entry[m].get('diff_vs_real_mean', float('nan')):+.4f}" for m in metrics])
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm", "seeds"] + metrics + [f"{m}_minus_real" for m in metrics])
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(json.dumps(dict(classes=names, arms=summary), indent=1), encoding="utf-8")
    return summary


def main(argv=None):
    args = parse_args(argv)
    args.output_dir = args.output_dir.expanduser().resolve()
    args.sets = args.sets.expanduser().resolve()
    folds = json.loads(args.folds.read_text(encoding="utf-8"))["folds"]
    arms = args.arms or sorted(p.name for p in args.sets.iterdir() if p.is_dir() and (p / "fold0").is_dir())
    missing = [f"{a}/fold{f['fold']}" for a in arms for f in folds if not (args.sets / a / f"fold{f['fold']}").is_dir()]
    if missing:
        raise SystemExit(f"missing in {args.sets}: {missing}")
    if args.generated_weight is not None and args.generated_weight < 0:
        raise SystemExit("--generated-weight must be 0 or more")
    if args.finetune_lr_scale <= 0:
        raise SystemExit("--finetune-lr-scale must be positive")
    if args.chunk_epochs is not None and args.chunk_epochs < 1:
        raise SystemExit("--chunk-epochs must be 1 or more")
    modules = import_modeling()
    config, data_setup, _ = modules
    names = class_names(data_setup)
    model_params = getattr(config, MODELS[args.model]).to_dict()
    if model_params.get("num_classes") != len(names):
        print(f"note: {MODELS[args.model]} has num_classes {model_params.get('num_classes')}, the labels give "
              f"{len(names)} ({', '.join(names)}); using {len(names)}")
        model_params["num_classes"] = len(names)
    if "output_size" in model_params:
        model_params["output_size"] = len(names)
    if args.model_params:
        model_params.update(json.loads(args.model_params))
    if args.inputs != "ibi":
        if args.model != "mambasleepnet":
            raise SystemExit(f"--inputs {args.inputs}: only mambasleepnet takes several input channels")
        if args.acc is None or not args.acc.expanduser().is_dir():
            raise SystemExit(f"--inputs {args.inputs} needs --acc, the folder of extract_acc.py files")
    use_inputs(dict(inputs=args.inputs, acc_dir=None if args.acc is None else str(args.acc.expanduser().resolve()),
                    chunk_epochs=args.chunk_epochs))
    if args.model == "mambasleepnet":
        model_params["num_features"] = len(CHANNELS[args.inputs])
    if args.check:
        batch = args.batch_size or model_params.get("BATCH_SIZE", 16)
        if args.chunk_epochs and not args.batch_size:
            batch = chunk_batch(batch, args.chunk_epochs)
        for f in folds:
            folder = args.sets / arms[0] / f"fold{f['fold']}"
            for part in ("train", "val", "test"):
                ids = training_ids(folder, f) if part == "train" else f[part]
                x, y, lengths, _ = next(iter(loader(data_setup, folder, ids, batch, False, 0)))
                print(f"{arms[0]} fold {f['fold']} {part}: {len(ids)} nights, batch x {tuple(x.shape)}, "
                      f"labels {sorted(set(y[y >= 0].tolist()))}")
        print(f"classes: {names}; arms: {arms}")
        return dict(status="checked", classes=names, arms=arms)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        for seed in args.seeds:
            run_one(arm, seed, folds, args, modules, names, model_params)
    summary = summarize(args.output_dir / run_name(args), names)
    print(f"summary: {args.output_dir / run_name(args) / 'summary.csv'}")
    return summary


if __name__ == "__main__":
    main()
