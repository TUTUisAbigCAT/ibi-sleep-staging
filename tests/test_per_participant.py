"""per_participant.py: per-participant kappa, paired tests and subgroups from per_participant.csv files."""
from __future__ import annotations

import contextlib
import csv
import io
import json

import numpy as np
import pytest


def write_arm(root, arm, seeds):
    """seeds: list of {subject: kappa or 'nan'}."""
    for i, values in enumerate(seeds):
        d = root / arm / f"seed{i}"
        d.mkdir(parents=True)
        with (d / "per_participant.csv").open("w", newline="") as stream:
            w = csv.writer(stream)
            w.writerow(["fold", "subject", "epochs", "accuracy", "kappa"])
            for k, (sid, kappa) in enumerate(values.items()):
                w.writerow([k % 5, sid, 800, 0.6, kappa])


@pytest.fixture
def run(tmp_path):
    rng = np.random.default_rng(0)
    sids = [f"S{i:03d}" for i in range(2, 42)]
    base = {s: float(rng.uniform(0.0, 0.4)) for s in sids}
    write_arm(tmp_path, "real", [{s: base[s] + d for s in sids} for d in (-0.01, 0.0, 0.01)])
    better = [{s: base[s] + 0.05 + float(rng.normal(0, 0.01)) for s in sids} for _ in range(3)]
    better[0]["S002"] = "nan"                                        # undefined in one seed: averaged over two
    write_arm(tmp_path, "real_chunk480", better)
    write_arm(tmp_path, "same", [{s: base[s] for s in sids}])
    folds = {"participants": {s: dict(ahi=[2, 8, 20, 40][i % 4]) for i, s in enumerate(sids)}}
    (tmp_path / "folds.json").write_text(json.dumps(folds))
    rows = ["SID,AGE,GENDER,BMI"] + [f"{s},{30 if i < 10 else 60},{'F' if i % 2 else 'M'},{[22, 27, 33][i % 3]}"
                                     for i, s in enumerate(sids)]
    (tmp_path / "info.csv").write_text("\n".join(rows) + "\n")
    return tmp_path, base


def test_paired_comparison_and_outputs(run):
    import per_participant

    root, base = run
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        out = per_participant.main(["--results", str(root), "--arms", "real", "real_chunk480", "same",
                                    "--folds", str(root / "folds.json"), "--meta", str(root / "info.csv"),
                                    "--bootstrap", "500", "--output-dir", str(root / "out")])
    d = out["distribution"]["real"]
    assert d["n"] == 40 and abs(d["median"] - float(np.median(list(base.values())))) < 1e-9
    p = out["paired"]["real_chunk480"]
    assert p["n"] == 40 and p["better"] >= 38 and p["p"] < 1e-6 and p["p_holm"] >= p["p"]
    assert 0.03 < p["mean_ci"][0] < p["mean_diff"] < p["mean_ci"][1] < 0.07
    assert out["paired"]["same"]["better"] == 0 and out["paired"]["same"]["worse"] == 0
    assert out["paired"]["same"]["p"] == 1.0
    assert out["subgroups"]["AHI"]["kappa"]["real"]["groups"]["Normal <5"]["n"] == 10
    assert out["subgroups"]["age"]["kappa"]["real"]["groups"]["younger <40"]["n"] == 10
    assert out["subgroups"]["sex"]["kappa"]["real"]["groups"]["female"]["n"] == 20
    assert out["subgroups"]["BMI"]["kappa"]["real"]["groups"]["BMI >=30"]["n"] == 13
    assert 0 <= out["subgroups"]["AHI"]["kappa"]["real"]["p"] <= 1          # Kruskal-Wallis, 4 groups
    gain = out["subgroups"]["sex"]["gain"]["real_chunk480"]                  # Mann-Whitney, 2 groups
    assert 0 <= gain["p"] <= 1 and 0.03 < gain["groups"]["male"]["median"] < 0.07
    assert out["subgroups"]["age"]["gain"]["same"]["p"] is None              # no gain anywhere: no test
    table = list(csv.DictReader((root / "out" / "per_participant_kappa.csv").open()))
    assert len(table) == 40 and table[0]["ahi_group"] == "Normal <5" and table[0]["age_group"] == "younger <40"
    assert table[0]["sex"] == "male" and table[0]["bmi_group"] == "BMI <25"
    assert (root / "out" / "per_participant_kappa.png").stat().st_size > 10_000
    assert "paired against real" in printed.getvalue() and "AGE" not in printed.getvalue()


def test_holm_and_missing_arm(run):
    import per_participant

    assert per_participant.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    root, _ = run
    with pytest.raises(SystemExit):
        per_participant.main(["--results", str(root), "--arms", "nothing_here"])
