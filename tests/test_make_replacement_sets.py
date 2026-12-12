from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EPOCH = 750


def night(stages, offset, rng):
    data = (0.9 + 0.05 * rng.standard_normal(len(stages) * EPOCH) + offset).astype(np.float32)[:, None]
    return dict(data=data, stages=np.repeat(np.asarray(stages, np.int64), EPOCH), fs=np.array(25), ahi=np.array(10.0),
                epoch_index=np.arange(len(stages)) + 2, synthetic=np.array(offset > 0))


class ReplacementSetsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        folder = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        self.sids = [f"S{i:03d}" for i in range(1, 11)]
        real, gen = folder / "real", folder / "gen_fold0"
        real.mkdir(); gen.mkdir()
        self.stages = {}
        for k, sid in enumerate(self.sids):
            stages = rng.choice([0, 1, 2, 3, 4], 40)
            self.stages[sid] = stages
            np.savez_compressed(real / f"{sid}.npz", **night(stages, 0.0, rng))
            np.savez_compressed(gen / f"{sid}.npz", **night(stages, 10.0, rng))     # generated: values + 10
        self.folds = folder / "folds.json"
        self.folds.write_text(json.dumps(dict(folds=[dict(fold=0, train=self.sids[:6], val=self.sids[6:8],
                                                            test=self.sids[8:], generator_train=self.sids[:8])])))
        self.folder, self.real = folder, real

    def tearDown(self):
        self.tmp.cleanup()

    def run_script(self, *arms, out="out"):
        import make_replacement_sets

        with contextlib.redirect_stdout(io.StringIO()):
            return make_replacement_sets.main(["--folds", str(self.folds), "--real", str(self.real),
                                               "--generated", str(self.folder / "gen_fold{fold}"),
                                               "--output-dir", str(self.folder / out), "--arms", *arms])

    def write_stretched(self, folder, bad=None):
        """Generated nights that do not follow the real ones: other length, other stage labels."""
        rng = np.random.default_rng(5)
        folder.mkdir()
        self.stretched = {}
        for k, sid in enumerate(self.sids):
            stages = np.repeat(self.stages[sid], 2)[: 40 + 3 * k]                # stretched: longer, other labels
            if sid == bad:
                stages = stages.copy()
                stages[0] = 7
            self.stretched[sid] = stages
            np.savez_compressed(folder / f"{sid}.npz", **night(stages, 20.0, rng))

    def test_aug_night_adds_the_generated_night_as_it_is(self):
        import make_replacement_sets

        self.write_stretched(self.folder / "stretch_fold0")
        args = ["--folds", str(self.folds), "--real", str(self.real), "--generated",
                str(self.folder / "stretch_fold{fold}"), "--output-dir", str(self.folder / "aug")]
        with contextlib.redirect_stdout(io.StringIO()) as log:
            names = make_replacement_sets.main(args + ["--arms", "aug:night", "--suffix", "stretch"])
        self.assertEqual(names, ["aug_night_stretch"])
        self.assertIn("epochs added", log.getvalue())
        folder = self.folder / "aug" / "aug_night_stretch" / "fold0"
        for sid in self.sids[:6]:
            self.assertTrue((folder / f"{sid}.npz").is_symlink())               # the real night stays
            copy = np.load(folder / f"{sid}__copy.npz")
            source = np.load(self.folder / "stretch_fold0" / f"{sid}.npz")
            np.testing.assert_array_equal(copy["data"], source["data"])
            np.testing.assert_array_equal(copy["stages"], np.repeat(self.stretched[sid], EPOCH))  # its own labels
            self.assertEqual(str(copy["replacement"]), "aug_night_stretch")
        for sid in self.sids[6:]:                                                # validation and test: real only
            self.assertTrue((folder / f"{sid}.npz").is_symlink())
            self.assertFalse((folder / f"{sid}__copy.npz").exists())
        manifest = json.loads((folder / "manifest.json").read_text())
        self.assertEqual(manifest["replaced"]["S002"]["epochs"], self.stretched["S002"].size)
        self.assertEqual(sum(manifest["replaced"]["S002"]["by_stage"].values()), self.stretched["S002"].size)
        self.assertEqual(len(manifest["copies"]), 6)

        with self.assertRaises(SystemExit):                                     # only as augmentation
            with contextlib.redirect_stdout(io.StringIO()):
                make_replacement_sets.main(args[:-1] + [str(self.folder / "aug2"), "--arms", "night"])
        with self.assertRaises(ValueError):                                     # gen arms need the same epochs
            with contextlib.redirect_stdout(io.StringIO()):
                make_replacement_sets.main(args[:-1] + [str(self.folder / "aug3"), "--arms", "aug:gen:all"])

    def test_aug_night_refuses_unknown_stage_codes(self):
        import make_replacement_sets

        self.write_stretched(self.folder / "bad_fold0", bad="S003")
        with self.assertRaises(ValueError):
            with contextlib.redirect_stdout(io.StringIO()):
                make_replacement_sets.main(["--folds", str(self.folds), "--real", str(self.real), "--generated",
                                            str(self.folder / "bad_fold{fold}"), "--output-dir",
                                            str(self.folder / "bad"), "--arms", "aug:night"])

    def test_arms(self):
        names = self.run_script("real", "gen:REM", "gen:Deep,REM", "gen:random0.2", "shuffled:random0.2",
                                "shuffled:REM")
        self.assertEqual(names, ["real", "gen_REM", "gen_Deep-REM", "gen_random20", "shuffled_random20",
                                 "shuffled_REM"])
        out = self.folder / "out"
        for sid in self.sids:
            self.assertTrue((out / "real" / "fold0" / f"{sid}.npz").is_symlink())
        for sid in self.sids[6:]:                                                # validation and test: real
            self.assertTrue((out / "gen_REM" / "fold0" / f"{sid}.npz").is_symlink())
        reals = {s: np.load(self.real / f"{s}.npz")["data"].reshape(-1, EPOCH) for s in self.sids}
        for sid in self.sids[:6]:
            z = np.load(out / "gen_REM" / "fold0" / f"{sid}.npz")
            data = z["data"].reshape(-1, EPOCH)
            rem = self.stages[sid] == 4
            self.assertTrue((data[rem] > 5).all())                               # generated windows
            np.testing.assert_array_equal(data[~rem], reals[sid][~rem])          # the rest untouched
            np.testing.assert_array_equal(z["replaced"].reshape(-1, EPOCH)[:, 0], rem.astype(np.uint8))
            np.testing.assert_array_equal(z["stages"], np.repeat(self.stages[sid], EPOCH))   # labels unchanged
            both = np.load(out / "gen_Deep-REM" / "fold0" / f"{sid}.npz")["replaced"].reshape(-1, EPOCH)[:, 0]
            np.testing.assert_array_equal(both, np.isin(self.stages[sid], [3, 4]).astype(np.uint8))
            g = np.load(out / "gen_random20" / "fold0" / f"{sid}.npz")["replaced"].reshape(-1, EPOCH)[:, 0]
            sh = np.load(out / "shuffled_random20" / "fold0" / f"{sid}.npz")
            np.testing.assert_array_equal(g, sh["replaced"].reshape(-1, EPOCH)[:, 0])   # the same epochs
            self.assertEqual(int(g.sum()), 8)                                    # 20 % of 40
            data = sh["data"].reshape(-1, EPOCH)
            for e in np.flatnonzero(g):                                          # real window, other person, same stage
                sources = [o for o in self.sids[:6] if o != sid
                           for k in np.flatnonzero(self.stages[o] == self.stages[sid][e])
                           if np.array_equal(reals[o][k], data[e])]
                self.assertTrue(sources)
        manifest = json.loads((out / "gen_REM" / "fold0" / "manifest.json").read_text())
        self.assertEqual(manifest["replaced"]["S001"]["by_stage"]["REM"], int((self.stages["S001"] == 4).sum()))
        with self.assertRaises(SystemExit):
            self.run_script("gen:REM")                                           # never overwritten

    def test_augmentation_arms(self):
        names = self.run_script("aug:gen:Deep", "aug:gen:N1,N2", "aug:gen:random0.1", "aug:gen:all", out="aug")
        self.assertEqual(names, ["aug_gen_Deep", "aug_gen_N1-N2", "aug_gen_random10", "aug_gen_all"])
        out = self.folder / "aug"
        reals = {s: np.load(self.real / f"{s}.npz")["data"].reshape(-1, EPOCH) for s in self.sids}
        for sid in self.sids[:6]:                                                # training: real night + a copy
            self.assertTrue((out / "aug_gen_Deep" / "fold0" / f"{sid}.npz").is_symlink())
            np.testing.assert_array_equal(np.load(out / "aug_gen_Deep" / "fold0" / f"{sid}.npz")["data"].reshape(-1, EPOCH),
                                          reals[sid])
            copy = np.load(out / "aug_gen_Deep" / "fold0" / f"{sid}__copy.npz")
            deep = self.stages[sid] == 3
            data = copy["data"].reshape(-1, EPOCH)
            self.assertTrue((data[deep] > 5).all())
            np.testing.assert_array_equal(data[~deep], reals[sid][~deep])
            np.testing.assert_array_equal(copy["stages"], np.repeat(self.stages[sid], EPOCH))
            light = np.load(out / "aug_gen_N1-N2" / "fold0" / f"{sid}__copy.npz")["replaced"].reshape(-1, EPOCH)[:, 0]
            np.testing.assert_array_equal(light, np.isin(self.stages[sid], [1, 2]).astype(np.uint8))
            self.assertEqual(int(np.load(out / "aug_gen_random10" / "fold0" / f"{sid}__copy.npz")["replaced"]
                                 .reshape(-1, EPOCH)[:, 0].sum()), 4)                     # 10 % of 40
            whole = np.load(out / "aug_gen_all" / "fold0" / f"{sid}__copy.npz")
            np.testing.assert_array_equal(whole["data"], np.load(self.folder / "gen_fold0" / f"{sid}.npz")["data"])
        for sid in self.sids[6:]:                                                # validation and test: real only
            self.assertTrue((out / "aug_gen_Deep" / "fold0" / f"{sid}.npz").is_symlink())
            self.assertFalse((out / "aug_gen_Deep" / "fold0" / f"{sid}__copy.npz").exists())
        manifest = json.loads((out / "aug_gen_all" / "fold0" / "manifest.json").read_text())
        self.assertTrue(manifest["augment"])
        self.assertEqual(len(manifest["copies"]), 6)
        self.assertAlmostEqual(manifest["replaced_share_of_training_epochs"], 1.0)
        half = self.run_script("aug0.5:gen:all", out="aug_half")
        self.assertEqual(half, ["aug50_gen_all"])
        folder = self.folder / "aug_half" / "aug50_gen_all" / "fold0"
        copies = sorted(p.name for p in folder.glob("*__copy.npz"))
        self.assertEqual(len(copies), 3)                                         # every second of 6 participants
        self.assertTrue(all(c[:-len("__copy.npz")] in self.sids[:6] for c in copies))
        self.assertTrue(all((folder / f"{sid}.npz").is_symlink() for sid in self.sids))
        self.assertEqual(sorted(json.loads((folder / "manifest.json").read_text())["copies"]), copies)
        again = self.run_script("aug0.5:gen:all", out="aug_half_again")
        self.assertEqual(sorted(p.name for p in (self.folder / "aug_half_again" / again[0] / "fold0").glob("*__copy.npz")),
                         copies)                                                 # the same participants each time
        for bad in ("aug:shuffled:REM", "shuffled:all", "aug:aug:gen:REM", "aug1.5:gen:all", "aug0:gen:all"):
            with self.assertRaises(ValueError):
                self.run_script(bad, out="bad_" + bad.replace(":", "_"))

    def test_several_generated_copies(self):
        import make_replacement_sets
        import run_folds

        rng = np.random.default_rng(5)
        second = self.folder / "gen2_fold0"
        second.mkdir()
        for sid in self.sids:
            np.savez_compressed(second / f"{sid}.npz", **night(self.stages[sid], 20.0, rng))   # a second generation
        args = ["--folds", str(self.folds), "--real", str(self.real), "--output-dir", str(self.folder / "aug3")]
        with contextlib.redirect_stdout(io.StringIO()):
            names = make_replacement_sets.main(args + ["--generated", str(self.folder / "gen_fold{fold}"),
                                                       str(self.folder / "gen2_fold{fold}"), "--arms", "aug2x:gen:all"])
        self.assertEqual(names, ["aug2x_gen_all"])
        folder = self.folder / "aug3" / "aug2x_gen_all" / "fold0"
        for sid in self.sids[:6]:
            first = np.load(folder / f"{sid}__copy.npz")["data"]
            other = np.load(folder / f"{sid}__copy2.npz")["data"]
            self.assertTrue(((first > 5) & (first < 15)).all())                 # from the first generation
            self.assertTrue((other > 15).all())                                  # from the second
        fold = json.loads(self.folds.read_text())["folds"][0]
        ids = run_folds.training_ids(folder, fold)
        self.assertEqual(len(ids), 18)                                           # 6 real + 2 x 6 generated
        self.assertEqual(ids[:6], fold["train"])
        manifest = json.loads((folder / "manifest.json").read_text())
        self.assertEqual(len(manifest["copies"]), 12)
        self.assertAlmostEqual(manifest["replaced_share_of_training_epochs"], 2.0)
        with self.assertRaises(SystemExit):                                      # the same night twice: refused
            make_replacement_sets.main(["--folds", str(self.folds), "--real", str(self.real),
                                        "--output-dir", str(self.folder / "aug3b"),
                                        "--generated", str(self.folder / "gen_fold{fold}"),
                                        str(self.folder / "gen_fold{fold}"), "--arms", "aug2x:gen:all"])
        with self.assertRaises(SystemExit):                                      # too few folders
            with contextlib.redirect_stdout(io.StringIO()):
                make_replacement_sets.main(["--folds", str(self.folds), "--real", str(self.real),
                                            "--output-dir", str(self.folder / "aug3c"),
                                            "--generated", str(self.folder / "gen_fold{fold}"), "--arms", "aug2x:gen:all"])

    def test_suffix_keeps_another_generator_apart(self):
        import make_replacement_sets
        import run_folds

        args = ["--folds", str(self.folds), "--real", str(self.real), "--generated", str(self.folder / "gen_fold{fold}"),
                "--output-dir", str(self.folder / "ctx")]
        with contextlib.redirect_stdout(io.StringIO()):
            names = make_replacement_sets.main(args + ["--arms", "aug:gen:all", "real", "--suffix", "ctx"])
        self.assertEqual(names, ["aug_gen_all_ctx", "real_ctx"])
        folder = self.folder / "ctx" / "aug_gen_all_ctx" / "fold0"
        fold = json.loads(self.folds.read_text())["folds"][0]
        self.assertEqual(len(run_folds.training_ids(folder, fold)), 12)          # 6 real + 6 generated
        self.assertEqual(json.loads((folder / "manifest.json").read_text())["arm"], "aug_gen_all_ctx")
        with self.assertRaises(SystemExit):
            make_replacement_sets.main(args[:-1] + [str(self.folder / "ctx2"), "--arms", "aug:gen:all",
                                                    "--suffix", "c-x"])

    def test_export_replaced_epochs(self):
        import export_replaced_epochs
        import make_replacement_sets

        with contextlib.redirect_stdout(io.StringIO()):
            for out, suffix in (("sel_a", None), ("sel_b", "again")):
                make_replacement_sets.main(["--folds", str(self.folds), "--real", str(self.real),
                                            "--generated", str(self.folder / "gen_fold{fold}"),
                                            "--output-dir", str(self.folder / out), "--arms", "gen:random0.2",
                                            "gen:REM"] + (["--suffix", suffix] if suffix else []))
            pattern = str(self.folder / "rows" / "random_fold{fold}.json")
            export_replaced_epochs.main(["--folds", str(self.folds), "--arm", str(self.folder / "sel_a" / "gen_random20"),
                                         "--output", pattern])
            same = export_replaced_epochs.main(["--folds", str(self.folds), "--arm", str(self.folder / "sel_a" / "gen_random20"),
                                                "--check-against", str(self.folder / "sel_b" / "gen_random20_again")])
            other = export_replaced_epochs.main(["--folds", str(self.folds), "--arm", str(self.folder / "sel_a" / "gen_random20"),
                                                 "--check-against", str(self.folder / "sel_a" / "gen_REM")])
        rows = json.loads((self.folder / "rows" / "random_fold0.json").read_text())
        self.assertEqual(sorted(rows), sorted(self.sids[:6]))                 # the training participants
        for sid, r in rows.items():
            with np.load(self.folder / "sel_a" / "gen_random20" / "fold0" / f"{sid}.npz") as z:
                n = z["data"].size // 750
                self.assertEqual(len(r), int(round(0.2 * n)))
                np.testing.assert_array_equal(np.flatnonzero(z["replaced"].reshape(-1, 750)[:, 0]), r)
        self.assertTrue(same)                                                  # same seed: same rows
        self.assertFalse(other)
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):     # never overwritten
            export_replaced_epochs.main(["--folds", str(self.folds), "--arm", str(self.folder / "sel_a" / "gen_random20"),
                                         "--output", pattern])

    def test_mismatched_nights_are_refused(self):
        rng = np.random.default_rng(1)
        np.savez_compressed(self.folder / "gen_fold0" / "S001.npz", **night(np.zeros(40, int), 10.0, rng))
        with self.assertRaises(ValueError):
            self.run_script("gen:REM", out="bad")


if __name__ == "__main__":
    unittest.main()
