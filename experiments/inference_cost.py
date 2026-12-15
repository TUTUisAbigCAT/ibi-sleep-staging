r"""What MambaSleepNet costs at inference: parameters, time per night and memory, by input length.

  python experiments/inference_cost.py [--chunks 1 120 480 night] [--night-epochs 750] [--inputs ibi ibi+acc] \
      [--repeats 20] [--cpu-repeats 3] [--cpu-threads 1] [--no-gpu] [--no-cpu] [--output COST.json]

The model is built from modeling/config.py (MambaSleepNetConfig, as run_folds.py builds it) with random weights:
the time and memory of a forward pass do not depend on the weight values. One night of --night-epochs 30-s epochs
(DREAMT averages about 750) is predicted the way run_folds.py --chunk-epochs L predicts a test night: cut into
chunks of L epochs (the last one shorter), all chunks in one batch; "night" is the whole night as one sequence.
Per input (ibi: 1 channel, ibi+acc: 3) and chunk length it prints
  parameters      total and per part (CNN per epoch, bidirectional Mamba, classifier), MB in float32
  GPU             median and 10-90 % range of --repeats timed passes (after 3 warm-up passes, synchronised),
                  peak memory allocated during a pass and the part above the weights and input (activations)
  CPU             median of --cpu-repeats passes with --cpu-threads threads (a phone or watch has few cores);
                  mamba_ssm's CUDA kernels are swapped for its PyTorch reference scan, which is slow, so this is
                  an upper bound for a CPU build of the same model
  first result    how much recording a prediction waits for: L x 30 s, or the whole night (the Mamba is
                  bidirectional, so even a chunk's first epoch waits for the chunk's last)
Ensembles and fusion run the single model several times: 3 seeds = 3 x, 2 arms x 3 seeds = 6 x the time and the
stored parameters (memory stays that of one model if they run one after another). Generated training data adds
nothing at inference: the model is the same. Not counted: PPG -> IBI and ACC preprocessing, reading the files.
--output writes everything as JSON.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np

CHANNELS = {"ibi": 1, "ibi+acc": 3}
EPOCH_SAMPLES = 750                     # 30 s at 25 Hz


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chunks", nargs="+", default=["1", "120", "480", "night"],
                        help="chunk lengths in epochs, or night (default 1 120 480 night)")
    parser.add_argument("--night-epochs", type=int, default=750)
    parser.add_argument("--inputs", nargs="+", choices=sorted(CHANNELS), default=["ibi", "ibi+acc"])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--cpu-repeats", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--no-cpu", action="store_true")
    parser.add_argument("--model-params", default=None, help="JSON overriding model constructor fields (tests)")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    chunks = []
    for c in args.chunks:
        if c == "night":
            chunks.append(None)
        elif c.isdigit() and int(c) >= 1:
            chunks.append(int(c))
        else:
            parser.error(f"--chunks: a positive number of epochs or night, not {c!r}")
    args.chunks = chunks
    if args.night_epochs < 1 or args.repeats < 1 or args.cpu_repeats < 1 or args.cpu_threads < 1:
        parser.error("--night-epochs, --repeats, --cpu-repeats and --cpu-threads must be positive")
    return args


def build(channels, overrides=None):
    import run_folds as rf

    config, _, engine = rf.import_modeling()
    import torch

    params = config.MambaSleepNetConfig.to_dict()
    params.update(num_features=channels, **(overrides or {}))
    model, _ = engine.setup_model_and_optimizer(model_name="mambasleepnet", model_params=params,
                                                device=torch.device("cpu"), saved_model_path=None,
                                                learning_rate=1e-3, weight_decay=1e-4, freeze_layers=False)
    return model.eval()


def parameters(model):
    count = lambda m: sum(p.numel() for p in m.parameters())
    parts = dict(cnn=count(model.feature_extractor), mamba=count(model.mamba_layers),
                 classifier=count(model.classifier))
    total = count(model)
    return dict(total=total, **parts, other=total - sum(parts.values()), mb_float32=total * 4 / 2 ** 20)


def night_batch(night_epochs, chunk, channels, seed=0):
    """(x, lengths): one night as run_folds predicts it, cut into chunks of `chunk` epochs (None: whole night)."""
    import torch

    chunk = night_epochs if chunk is None else min(chunk, night_epochs)
    k = math.ceil(night_epochs / chunk)
    lengths = [chunk] * (k - 1) + [night_epochs - chunk * (k - 1)]
    g = torch.Generator().manual_seed(seed)
    shape = (k, chunk, channels, EPOCH_SAMPLES) if channels > 1 else (k, chunk, EPOCH_SAMPLES)
    x = 0.9 + 0.05 * torch.randn(shape, generator=g)
    for i, n in enumerate(lengths):
        x[i, n:] = 0                                       # padding, as the collate function leaves it
    return x, torch.tensor(lengths, dtype=torch.long)


def timed(run, repeats, sync=lambda: None):
    times = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        run()
        sync()
        times.append(time.perf_counter() - start)
    return times


def summary(times):
    return dict(median_ms=1e3 * statistics.median(times), p10_ms=1e3 * float(np.percentile(times, 10)),
                p90_ms=1e3 * float(np.percentile(times, 90)), repeats=len(times))


def gpu_cost(model, x, lengths, repeats):
    import torch

    device = torch.device("cuda")
    model = model.to(device)
    x, lengths = x.to(device), lengths.to(device)
    with torch.inference_mode():
        for _ in range(3):
            model(x, lengths)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        times = timed(lambda: model(x, lengths), repeats, torch.cuda.synchronize)
        peak = torch.cuda.max_memory_allocated()
    out = dict(summary(times), peak_mb=peak / 2 ** 20, activations_mb=(peak - base) / 2 ** 20)
    model.to("cpu")
    del x, lengths
    torch.cuda.empty_cache()
    return out


@contextlib.contextmanager
def cpu_mamba(model):
    """Run mamba_ssm's Mamba layers on CPU with its PyTorch reference scan (no CUDA kernels); yields a note."""
    try:
        import mamba_ssm.modules.mamba_simple as ms
        from mamba_ssm.ops.selective_scan_interface import selective_scan_ref
    except Exception:                                      # the tests' stand-in Mamba runs on CPU as it is
        yield "Mamba stand-in or no mamba_ssm modules: run as is"
        return
    saved = (ms.causal_conv1d_fn, ms.selective_scan_fn)
    layers = [m for m in model.modules() if isinstance(m, ms.Mamba)]
    fast = [m.use_fast_path for m in layers]
    ms.causal_conv1d_fn, ms.selective_scan_fn = None, selective_scan_ref
    for m in layers:
        m.use_fast_path = False
    try:
        yield "mamba_ssm reference scan (PyTorch): an upper bound for a CPU build"
    finally:
        ms.causal_conv1d_fn, ms.selective_scan_fn = saved
        for m, f in zip(layers, fast):
            m.use_fast_path = f


def cpu_cost(model, x, lengths, repeats, threads):
    import torch

    before = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        with cpu_mamba(model) as note, torch.inference_mode():
            model(x, lengths)                                  # warm-up
            times = timed(lambda: model(x, lengths), repeats)
    finally:
        torch.set_num_threads(before)
    return dict(summary(times), threads=threads, note=note)


def waits(chunk, night_epochs):
    if chunk is None or chunk >= night_epochs:
        return "whole night"
    seconds = chunk * 30
    if seconds < 60:
        return f"{seconds} s"
    return f"{seconds / 60:g} min" if seconds < 3600 else f"{seconds / 3600:g} h"


def label(chunk):
    return "night" if chunk is None else {1: "30 s", 120: "1 h", 480: "4 h"}.get(chunk, f"{chunk} epochs")


def main(argv=None):
    args = parse_args(argv)
    import torch

    overrides = json.loads(args.model_params) if args.model_params else None
    use_gpu = not args.no_gpu and torch.cuda.is_available()
    env = dict(torch=torch.__version__, python=platform.python_version(), machine=platform.machine(),
               gpu=torch.cuda.get_device_name(0) if use_gpu else None, night_epochs=args.night_epochs,
               cpu_threads=args.cpu_threads, weights="random (timing does not depend on them)")
    try:
        import mamba_ssm
        env["mamba_ssm"] = getattr(mamba_ssm, "__version__", "unknown")
    except Exception:
        env["mamba_ssm"] = None
    if not args.no_gpu and not use_gpu:
        print("no CUDA device: GPU columns skipped")
    rows, params = [], {}
    for inputs in args.inputs:
        channels = CHANNELS[inputs]
        model = build(channels, overrides)
        params[inputs] = parameters(model)
        for chunk in args.chunks:
            x, lengths = night_batch(args.night_epochs, chunk, channels)
            row = dict(inputs=inputs, chunk_epochs=chunk, chunk=label(chunk), batch_chunks=int(lengths.numel()),
                       first_result_after=waits(chunk, args.night_epochs))
            if use_gpu:
                row["gpu"] = gpu_cost(copy.deepcopy(model), x, lengths, args.repeats)
            if not args.no_cpu:
                try:
                    row["cpu"] = cpu_cost(model, x, lengths, args.cpu_repeats, args.cpu_threads)
                except Exception as error:                 # e.g. a mamba_ssm version whose layers do not run on CPU
                    row["cpu"] = dict(error=f"{type(error).__name__}: {error}"[:300])
            rows.append(row)
            print(f"  measured {inputs} {row['chunk']}", flush=True)
    print(f"\n== parameters (MambaSleepNet, {', '.join(args.inputs)})")
    for inputs, p in params.items():
        print(f"{inputs:8s} total {p['total']:,} ({p['mb_float32']:.2f} MB float32): CNN {p['cnn']:,}, "
              f"Mamba {p['mamba']:,}, classifier {p['classifier']:,}")
    print(f"\n== one night of {args.night_epochs} epochs ({args.night_epochs * 30 / 3600:.2f} h)"
          + (f", GPU {env['gpu']}" if use_gpu else ""))
    head = f"{'inputs':8s} {'input length':12s} {'chunks':>6s} {'first result':>13s}"
    if use_gpu:
        head += f" {'GPU ms (10-90 %)':>22s} {'GPU peak MB':>12s} {'activ. MB':>10s}"
    if not args.no_cpu:
        head += f" {'CPU ms':>10s}"
    print(head)
    for r in rows:
        line = f"{r['inputs']:8s} {r['chunk']:12s} {r['batch_chunks']:6d} {r['first_result_after']:>13s}"
        if "gpu" in r:
            g = r["gpu"]
            line += (f" {g['median_ms']:8.1f} ({g['p10_ms']:5.1f}-{g['p90_ms']:5.1f})"
                     f" {g['peak_mb']:12.1f} {g['activations_mb']:10.1f}")
        if "cpu" in r:
            line += f" {r['cpu']['median_ms']:10.1f}" if "error" not in r["cpu"] else f" {'failed':>10s}"
        print(line)
    measured = [r["cpu"] for r in rows if "cpu" in r and "error" not in r["cpu"]]
    if measured:
        print(f"CPU: {measured[0]['threads']} thread(s); {measured[0]['note']}")
    for error in sorted({r["cpu"]["error"] for r in rows if "error" in r.get("cpu", {})}):
        print(f"CPU failed: {error}")
    print("Ensembles: 3 seeds = 3 x the time and stored parameters; fusion of 2 arms x 3 seeds = 6 x.")
    result = dict(environment=env, parameters=params, rows=rows)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"written: {args.output}")
    return result


if __name__ == "__main__":
    main()
