"""participant_baseline.py: the generator's baseline condition, the same windows as condition_r2.py."""
from __future__ import annotations

import contextlib
import csv
import io
import math
import statistics

import numpy as np
import pytest

from test_condition_r2 import make_data


def test_baseline_matches_condition_r2_and_never_overwrites(tmp_path):
    import condition_r2
    import participant_baseline

    make_data(tmp_path, people=6, epochs=60)
    short = np.zeros((750 * 10, 1), np.float32)                          # a night with too few usable windows
    np.savez_compressed(tmp_path / "S099.npz", data=short, stages=np.zeros(750 * 10, int), fs=np.array(25))
    out = tmp_path / "base" / "baseline.csv"
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        result = participant_baseline.main(["--real", str(tmp_path), "--output", str(out)])
    assert result["written"] == 6 and result["left_out"] == 1
    rows = list(csv.DictReader(out.read_text().splitlines()))
    assert [r["SID"] for r in rows] == [f"S{i + 2:03d}" for i in range(6)]
    assert list(rows[0]) == ["SID", "baseline_mean_ibi_ms", "baseline_log_sdnn", "epochs"]
    windows = condition_r2.night_rows(tmp_path / "S002.npz", 0.5, 10)
    assert int(rows[0]["epochs"]) == len(windows)
    assert math.isclose(float(rows[0]["baseline_mean_ibi_ms"]), statistics.median(w["mean_ibi"] for w in windows),
                        abs_tol=1e-3)
    assert math.isclose(float(rows[0]["baseline_log_sdnn"]), statistics.median(w["log_sdnn"] for w in windows),
                        abs_tol=1e-5)
    assert 600 < float(rows[0]["baseline_mean_ibi_ms"]) < 1100
    assert "S002" not in printed.getvalue()                               # group-level numbers only
    with pytest.raises(SystemExit):
        participant_baseline.main(["--real", str(tmp_path), "--output", str(out)])
