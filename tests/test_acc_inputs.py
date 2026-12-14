"""Wrist-acceleration input channels (modeling/acc_inputs.py) and SSDataset with inputs ibi+acc / acc."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import acc_inputs
import data_setup

EPOCH = 750


def posture_night(rng):
    """4 epochs: z up (|a| 1.02 g) for two, x up (|a| 0.98 g) for two; a movement burst in epoch 1."""
    xyz = np.zeros((4, EPOCH, 3))
    xyz[:2, :, 2] = 1.02
    xyz[2:, :, 0] = 0.98
    xyz += rng.normal(0, 0.002, xyz.shape)
    xyz[1, 300:400] += 0.3 * np.sin(np.arange(100) * 2.0)[:, None]
    return xyz


def test_activity_ignores_posture_offsets_and_keeps_movement():
    xyz = posture_night(np.random.default_rng(0))
    xyz[3, 100:200] = np.nan                                           # 4 s without ACC
    features = acc_inputs.acc_features(xyz)
    assert features.shape == (4, EPOCH, 2) and features.dtype == np.float32
    activity, angle = features[..., 0], features[..., 1]
    far = np.ones((4, EPOCH), bool)
    far[1, 250:450] = False                                            # the burst and 2 s around it
    far[1, 700:] = far[2, :50] = False                                 # the posture change (2 s)
    far[3, 50:250] = False                                             # around the gap
    assert np.median(activity[far]) < 0.3                              # the 40 mg posture offset is gone
    assert np.median(activity[1, 300:400]) > 2.0                       # 0.3 g movement: log1p(~20)
    assert np.allclose(angle[0], 1.0, atol=0.02)                       # z up: 90 deg
    assert np.allclose(angle[2], 0.0, atol=0.02)                       # x up: 0 deg
    assert (features[3, 100:200] == 0).all()                           # missing -> 0
    with pytest.raises(ValueError):
        acc_inputs.acc_features(xyz[:, :700])


def write_acc(folder, sid, index, rng):
    xyz = np.stack([posture_night(rng)[k % 4] for k in range(len(index))]).astype(np.float32)
    np.savez_compressed(folder / f"{sid}.npz", acc_xyz=xyz, epoch_index=np.asarray(index))
    return acc_inputs.acc_features(xyz)


def write_night(folder, name, index, rng):
    n = len(index)
    np.savez_compressed(folder / f"{name}.npz", data=(0.9 + 0.05 * rng.standard_normal((n * EPOCH, 1))).astype(np.float32),
                        stages=np.repeat(rng.choice([0, 2, 3, 4], n), EPOCH), fs=np.array(25), ahi=np.array(5.0),
                        epoch_index=np.asarray(index))


def test_dataset_adds_the_acc_of_each_nights_epochs(tmp_path):
    rng = np.random.default_rng(1)
    acc, nights = tmp_path / "acc", tmp_path / "nights"
    acc.mkdir(); nights.mkdir()
    features = write_acc(acc, "S001", np.arange(10, 18), rng)          # epochs 10..17 of the PSG grid
    write_night(nights, "S001", [11, 12, 13, 15, 16], rng)            # a night skips epoch 14
    write_night(nights, "S001__copy2", [11, 11, 12, 16, 17, 17], rng) # a stretched copy repeats epochs
    write_night(nights, "S002", [1, 2], rng)
    acc_inputs._CACHE.clear()

    ibi_only = data_setup.SSDataset(dir=nights, dataset="dreamt_pibi", file_list=["S001.npz"])
    x, y, n, _ = ibi_only[0]
    assert x.shape == (5, EPOCH) and n == 5

    both = data_setup.SSDataset(dir=nights, dataset="dreamt_pibi", file_list=["S001.npz", "S001__copy2.npz"],
                                inputs="ibi+acc", acc_dir=acc)
    x, y2, n, _ = both[0]
    assert x.shape == (5, 3, EPOCH) and n == 5
    assert torch.equal(x[:, 0], ibi_only[0][0]) and torch.equal(y2, y)
    rows = [1, 2, 3, 5, 6]
    assert np.allclose(x[:, 1:].numpy(), features[rows].transpose(0, 2, 1))
    x, _, n, _ = both[1]
    assert np.allclose(x[:, 1:].numpy(), features[[1, 1, 2, 6, 7, 7]].transpose(0, 2, 1))

    only = data_setup.SSDataset(dir=nights, dataset="dreamt_pibi", file_list=["S001.npz"], inputs="acc", acc_dir=acc)
    assert only[0][0].shape == (5, 2, EPOCH)
    batch = data_setup.SSDataset.collate_fn([both[0][:4], both[1][:4]])
    assert batch[0].shape == (2, 6, 3, EPOCH)

    with pytest.raises(FileNotFoundError):                             # no ACC file for S002
        data_setup.SSDataset(dir=nights, dataset="dreamt_pibi", file_list=["S002.npz"], inputs="acc", acc_dir=acc)
    write_night(nights, "S001__copy3", [11, 19], rng)                 # epoch 19 has no ACC
    with pytest.raises(ValueError):
        data_setup.SSDataset(dir=nights, dataset="dreamt_pibi", file_list=["S001__copy3.npz"], inputs="acc",
                             acc_dir=acc)[0]
    with pytest.raises(ValueError):
        data_setup.SSDataset(dir=nights, dataset="dreamt_pibi", file_list=["S001.npz"], inputs="ibi+acc")
    with np.load(nights / "S001__copy2.npz") as z:                     # a hypnogram-transfer night: refused
        np.savez_compressed(nights / "S001__copy4.npz", donor=np.array("S009"), **{k: z[k] for k in z.files})
    with pytest.raises(ValueError, match="donor"):
        data_setup.SSDataset(dir=nights, dataset="dreamt_pibi", file_list=["S001__copy4.npz"], inputs="ibi+acc",
                             acc_dir=acc)[0]
    assert data_setup.SSDataset(dir=nights, dataset="dreamt_pibi", file_list=["S001__copy4.npz"])[0][0].ndim == 2


def test_mamba_takes_several_channels():
    from models.mamba_sleepnet import MambaSleepNet

    torch.manual_seed(0)
    model = MambaSleepNet(num_features=3, hidden_dim=16, num_mamba_layers=1, d_state=4).eval()
    x = torch.randn(2, 7, 3, EPOCH)
    out = model(x, torch.tensor([7, 4]))
    assert out.shape == (2, 7, 4)
    padded = x.clone()
    padded[1, 4:] = 99.0                                               # padding does not change the valid epochs
    assert torch.allclose(model(padded, torch.tensor([7, 4]))[1, :4], out[1, :4], atol=1e-5)
    one = MambaSleepNet(num_features=1, hidden_dim=16, num_mamba_layers=1, d_state=4)
    assert one(torch.randn(2, 5, EPOCH)).shape == (2, 5, 4)          # IBI only: [batch, epochs, samples] as before


def test_channel_lists_agree():
    import run_folds
    assert {k: tuple(v) for k, v in run_folds.CHANNELS.items()} == acc_inputs.INPUTS
