"""Wrist-acceleration input channels for the sleep-staging models.

The ACC files are those of dataset-generation-ppg50/scripts/extract_acc.py: per participant <SID>.npz with acc_xyz
[n, 750, 3] (g, 25 Hz, NaN where missing) and epoch_index [n] on the PSG grid of the IBI nights. A night NPZ carries
its own epoch_index (a generated copy <SID>__copy*.npz too, with repeats for stretched nights), so each 30-s window
of a night gets the ACC of the same participant and the same PSG epoch.

Two channels per 25 Hz sample:
  activity  log1p(| |a| - baseline | / 10 mg), baseline the median of the 1-s mean magnitudes over the 5 s around
            the sample: movement only, without the posture-dependent offset of an uncalibrated sensor;
  angle     arm angle atan(z / sqrt(x^2 + y^2)) / 90 deg, in [-1, 1]: posture and its changes.
Fixed transforms only (nothing fitted on data). Missing samples are 0 in both channels.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

CHANNELS = ("activity", "angle")
INPUTS = {"ibi": ("ibi",), "ibi+acc": ("ibi",) + CHANNELS, "acc": CHANNELS}
FS = 25
EPOCH = 750
ACTIVITY_UNIT_G = 0.01
BASELINE_SECONDS = 5

_CACHE = {}


def acc_features(acc_xyz):
    """[n, 750, 3] acceleration in g (NaN = missing) -> [n, 750, 2] float32 (activity, angle)."""
    from scipy.ndimage import median_filter

    xyz = np.asarray(acc_xyz, dtype=np.float64)
    if xyz.ndim != 3 or xyz.shape[1:] != (EPOCH, 3):
        raise ValueError(f"acc_xyz must be [n, {EPOCH}, 3], got {xyz.shape}")
    n = xyz.shape[0]
    flat = xyz.reshape(-1, 3)
    missing = ~np.isfinite(flat).all(axis=1)
    clean = np.where(missing[:, None], 0.0, flat)
    magnitude = np.sqrt((clean ** 2).sum(axis=1))
    present = (~missing).reshape(-1, FS)
    counts = present.sum(axis=1)
    per_second = np.where(counts > 0, magnitude.reshape(-1, FS).sum(axis=1) / np.maximum(counts, 1), np.nan)
    fill = float(np.nanmedian(per_second)) if np.isfinite(per_second).any() else 1.0
    per_second = np.where(np.isfinite(per_second), per_second, fill)
    baseline = np.repeat(median_filter(per_second, size=BASELINE_SECONDS, mode="nearest"), FS)
    activity = np.log1p(np.abs(magnitude - baseline) / ACTIVITY_UNIT_G)
    angle = np.degrees(np.arctan2(clean[:, 2], np.hypot(clean[:, 0], clean[:, 1]))) / 90.0
    activity[missing] = 0.0
    angle[missing] = 0.0
    return np.stack([activity, angle], axis=1).reshape(n, EPOCH, len(CHANNELS)).astype(np.float32)


def subject_of(stem):
    """S002__copy2 -> S002."""
    return str(stem).split("__")[0]


def participant(acc_dir, sid):
    """(features [n, 750, 2], {epoch_index: row}) of one participant, computed once per process."""
    key = (str(Path(acc_dir).expanduser().resolve()), sid)
    if key not in _CACHE:
        path = Path(key[0]) / f"{sid}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"no ACC file for {sid}: {path}")
        with np.load(path) as z:
            features = acc_features(z["acc_xyz"])
            position = {int(e): k for k, e in enumerate(z["epoch_index"])}
        _CACHE[key] = (features, position)
    return _CACHE[key]


def night_channels(acc_dir, sid, epoch_index):
    """[len(epoch_index), 750, 2] ACC channels for a night's epochs (epoch_index on the PSG grid)."""
    features, position = participant(acc_dir, sid)
    rows = []
    for e in np.asarray(epoch_index).reshape(-1):
        if int(e) not in position:
            raise ValueError(f"{sid}: epoch {int(e)} of the night is not in the ACC file")
        rows.append(position[int(e)])
    return features[np.asarray(rows, dtype=np.int64)]
