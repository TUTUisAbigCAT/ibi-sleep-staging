"""HMM smoothing and validation-tuned fusion weights in experiments/ensemble_eval.py."""
from __future__ import annotations

import numpy as np

import ensemble_eval as ee
import run_folds as rf

MAP = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3}


def hypnogram(rng, n):
    out = []
    while len(out) < n:
        out += [int(rng.choice([0, 1, 2, 3]))] * int(rng.integers(10, 40))
    return np.array(out[:n])


def noisy(rng, true, sure=0.55, flip=0.35):
    """Probabilities right on most epochs, with isolated confident mistakes."""
    probs = np.full((true.size, 4), (1 - sure) / 3)
    probs[np.arange(true.size), true] = sure
    wrong = rng.random(true.size) < flip
    other = (true + rng.integers(1, 4, true.size)) % 4
    probs[wrong] = (1 - sure) / 3
    probs[wrong, other[wrong]] = sure
    return probs


def folds_and_truth(rng):
    sids = [f"S{i}" for i in range(6)]
    folds = [dict(fold=0, train=[], val=sids[:3], test=sids[3:]), dict(fold=1, train=[], val=sids[3:], test=sids[:3])]
    true = {s: hypnogram(rng, 300) for s in sids}
    return folds, true


def stats_from(true, folds):
    out = []
    for _ in folds:
        counts, shares = np.ones((4, 4)), np.ones(4)
        for t in true.values():
            np.add.at(shares, t, 1)
            np.add.at(counts, (t[:-1], t[1:]), 1)
        out.append((counts / counts.sum(1, keepdims=True), shares / shares.sum()))
    return out


def test_smooth_is_identity_without_transitions_and_fixes_flips():
    rng = np.random.default_rng(0)
    true = hypnogram(rng, 400)
    probs = noisy(rng, true)
    prior = np.full(4, 0.25)
    assert np.allclose(ee.smooth(probs, np.tile(prior, (4, 1)), prior), probs / probs.sum(1, keepdims=True))
    stay = np.full((4, 4), 0.01) + np.eye(4) * 0.96
    smoothed = ee.smooth(probs, stay / stay.sum(1, keepdims=True), prior)
    assert (np.argmax(smoothed, 1) == true).mean() > (np.argmax(probs, 1) == true).mean() + 0.2


def test_hmm_strength_is_chosen_on_validation():
    rng = np.random.default_rng(1)
    folds, true = folds_and_truth(rng)
    nights = [{s: (true[s], noisy(rng, true[s])) for s in true} for _ in folds]
    scores, strengths, smoothed = ee.hmm_smoothed(nights, folds, stats_from(true, folds), 4, "macro_f1")
    plain = ee.argmax_rows(nights, folds, 4)
    assert all(lam >= 0.6 for lam in strengths) and scores["macro_f1"] > plain["macro_f1"] + 0.1
    clean = [{s: (true[s], np.eye(4)[true[s]] * 0.9 + 0.025) for s in true} for _ in folds]
    _, strengths, _ = ee.hmm_smoothed(clean, folds, stats_from(true, folds), 4, "macro_f1")
    assert strengths == [0.0, 0.0]                                    # nothing to gain: the weakest


def test_weights_follow_the_informative_arm_and_ties_stay_equal():
    rng = np.random.default_rng(2)
    folds, true = folds_and_truth(rng)
    good = [{s: (true[s], noisy(rng, true[s], sure=0.6, flip=0.1)) for s in true} for _ in folds]
    junk = [{s: (true[s], rng.dirichlet(np.ones(4), true[s].size)) for s in true} for _ in folds]
    scores, weights, _ = ee.weighted([junk, good], folds, 4, "macro_f1", 0.1)
    assert all(w[1] >= 0.6 for w in weights)
    equal = rf.scores(*ee.pooled([{s: (t, (junk[i][s][1] + good[i][s][1]) / 2) for s, (t, _) in good[i].items()}
                                  for i in range(2)], "test", folds, lambda i, p: np.argmax(p, 1)), 4)
    assert scores["macro_f1"] >= equal["macro_f1"] - 1e-9
    _, weights, _ = ee.weighted([good, good], folds, 4, "macro_f1", 0.1)
    assert weights == [[0.5, 0.5], [0.5, 0.5]]
    assert len(ee.simplex(3, 0.1)) == 66 and all(abs(w.sum() - 1) < 1e-9 for w in ee.simplex(3, 0.25))


def test_combination_rows_and_transition_stats(tmp_path):
    rng = np.random.default_rng(3)
    folds, true = folds_and_truth(rng)
    probs = {a: {s: [{sid: (true[sid], noisy(rng, true[sid])) for sid in true} for _ in folds] for s in range(2)}
             for a in ("x", "y")}
    res = ee.evaluate_combination(["x", "y"], probs, folds, 4, "macro_f1", hmm=stats_from(true, folds),
                                  weight_step=0.25)
    assert {"ensemble", "ensemble + bias", "ensemble + hmm", "weighted", "weighted + hmm"} <= set(res["rows"])
    assert len(res["weights"]) == 2 and set(res["hmm"]) == {"ensemble", "weighted"}
    arm = ee.evaluate_arm("x", probs["x"], folds, 4, "macro_f1", hmm=stats_from(true, folds))
    assert list(arm["rows"])[-1] == "ensemble + hmm" and len(arm["hmm"]) == 2
    assert "ensemble + hmm" not in ee.evaluate_arm("x", probs["x"], folds, 4, "macro_f1")["rows"]

    folds_t = [dict(fold=0, train=["A", "B"], val=[], test=[])]
    d = tmp_path / "real" / "fold0"
    d.mkdir(parents=True)
    for sid in ("A", "B"):
        codes = np.array([0] * 20 + [2] * 50 + [3] * 20 + [4] * 30 + [5] * 2)
        np.savez(d / f"{sid}.npz", stages=np.repeat(codes, ee.EPOCH))
    (transitions, shares), = ee.transition_stats(tmp_path, folds_t, 4, lambda c: np.array([MAP.get(int(x), -1) for x in c]))
    assert np.allclose(transitions.sum(1), 1) and (np.diag(transitions) > 0.85).all()
    assert abs(shares[1] - 101 / 244) < 1e-9                         # 2 x 50 Light + 1, of 2 x 120 + 4


def test_output_name_stays_short():
    short = ee.output_name(["real"], ["real_acc+real"])
    assert short == "ensemble_real_real_acc+real.json"
    assert ee.output_name(["real"], [], hmm=True, tune_weights=True) == "ensemble_real_hmm_tuned.json"
    arms = [f"aug_gen_all_variant_number_{k}" for k in range(8)]
    long = ee.output_name(arms, [f"real_acc+{a}" for a in arms], hmm=True)
    assert len(long) < 80 and long.startswith("ensemble_8arms_8combos_hmm_") and long.endswith(".json")
    assert long == ee.output_name(arms, [f"real_acc+{a}" for a in arms], hmm=True)     # the same run, the same file
