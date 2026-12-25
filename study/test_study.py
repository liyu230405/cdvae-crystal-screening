"""Fast checks of the deposited study outputs and guarded CLI. Run from the repository root."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import json, sys, unittest, tempfile, os
import pandas as pd
from pymatgen.core import Lattice, Structure

sys.path.insert(0, str(Path("scripts").resolve()))
import benchmark_checked as checked
from analyze import Checked

ROOT = Path(
    os.environ.get("STUDY_RESULTS", Path(__file__).resolve().parent / "results")
)


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = pd.read_csv(ROOT / "reference_sweep.csv")
        cls.b = pd.read_csv(ROOT / "baseline_sweep.csv")
        cls.r = pd.read_csv(ROOT / "baseline_rows.csv").merge(
            pd.read_csv(ROOT / "alloy.csv"),
            on=["seed", "file", "sha256", "all_metals"],
            validate="one_to_one",
        )

    def test_replay_hits(self):
        x = pd.read_csv(ROOT / "known_copies.csv", dtype=str)
        self.assertEqual(x.row.nunique(), 320)
        for k in ["0.2", "0.35", "0.5"]:
            self.assertTrue(
                all(i in j.split() for i, j in zip(x.row, x["matched_1based_" + k]))
            )

    def test_replay_sweeps(self):
        x = self.refs
        self.assertEqual(len(x), 51 * 8 * 3)
        self.assertTrue((x.query("rows==27136").false_novel == 0).all())
        self.assertTrue(
            (x.groupby(["rep", "stol"]).false_novel.diff().dropna() <= 0).all()
        )
        self.assertEqual(
            x.query("rep==-1 and rows==3000 and stol==0.5").false_novel.item(), 294
        )

    def test_budget(self):
        self.assertEqual(len(self.b), 5 * 3 * 8)
        self.assertEqual(len(self.r), 320)
        self.assertTrue((self.r.groupby("seed").size() == 64).all())
        self.assertTrue(
            (self.b.groupby(["seed", "stol"]).strict_vun.diff().dropna() <= 0).all()
        )

    def test_join(self):
        x = self.r
        self.assertTrue((x.joint == (x.strict_vun & x.hard)).all())
        self.assertTrue((x.hard == (x.geometry_only & x.oxi)).all())
        self.assertEqual(
            (x.valid.sum(), x.strict_vun.sum(), x.hard.sum(), x.joint.sum()),
            (264, 260, 19, 13),
        )
        for _, r in self.b.query("stol==0.5 and rows==27136").iterrows():
            sub = x[x.seed == r.seed]
            for k in [
                "valid",
                "strict_vun",
                "hard",
                "novel_formula",
                "novel_structure",
                "joint",
            ]:
                self.assertEqual(sub[k].sum(), r[k])

    def test_alloy_ablation(self):
        x = self.r
        metals = x[x.all_metals & (x.n_elements > 1)]
        self.assertEqual(
            (
                len(metals),
                metals.strict_vun.sum(),
                metals.geometry_only.sum(),
                metals.hard.sum(),
            ),
            (216, 216, 114, 0),
        )
        self.assertTrue((metals.oxidation_result == "oxidation_guess_empty").all())
        self.assertFalse((x.no_alloy_shortcut & ~x.default_comp).any())
        self.assertEqual((x.no_alloy_shortcut & x.strict_vun).sum(), 90)

    def test_order_stress(self):
        x = pd.read_csv(ROOT / "order_stress.csv")
        self.assertEqual(len(x), 40)
        self.assertEqual(list(x.iloc[:, 3:].sum()), [0, 40, 40, 40])

    def test_legacy_cli_crosscheck(self):
        for k, n in [(3000, 3000), (0, 27136)]:
            d = json.loads((ROOT / f"cli_{k}.json").read_text())
            r = self.b.query("seed==20260528 and stol==0.5 and rows==@n").iloc[0]
            for f in ["strict_vun", "novel_structure", "novel_formula"]:
                self.assertEqual(d[f + "_count"], r[f])
            self.assertEqual(d["valid"], r.valid)
        historic = json.loads(
            Path(
                "results/benchmarks/benchmark_random_sub_mp20_baseline.json"
            ).read_text()
        )
        new = json.loads((ROOT / "cli_3000.json").read_text())

        def compare(a, b):
            if isinstance(a, dict):
                self.assertEqual(a.keys(), b.keys())
                for key in a:
                    compare(a[key], b[key])
            elif isinstance(a, float):
                import math

                self.assertTrue(math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-9))
            else:
                self.assertEqual(a, b)

        compare(historic, new)


class CheckedCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a = SimpleNamespace(
            out=Path(tmp.name) / "out",
            cifs=Path("examples/generated/perov_5"),
            train_csv=Path("data/perov_5_tiny/train.csv"),
            scope="demo",
            limit=0,
            dataset="perov",
            run_id="smoke",
        )

    def test_scope_and_fresh_output(self):
        s = checked.run(self.a)
        self.assertEqual((s["strict_first_count"], s["strict_vun_count"]), (3, 3))
        self.assertIsNone(s["seen_formula_novel_structure_rate"])
        with self.assertRaises(ValueError):
            checked.run(self.a)

    def test_tiny_cannot_be_full(self):
        self.a.scope = "full"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            checked.run(self.a)

    def test_fail_closed(self):
        with patch.object(
            checked.q, "evaluate_one", return_value={"reason": "eval_error: synthetic"}
        ):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                checked.run(self.a)
        self.assertFalse(self.a.out.exists())

    def test_invalid_match(self):
        mock = Mock()
        mock.fit.side_effect = RuntimeError("injected")
        g = checked.Guard(mock)
        xs = [dict(valid=True, structure=object()) for _ in range(2)]
        checked.b.assign_unique_clusters(xs, g)
        with self.assertRaisesRegex(ValueError, "matcher errors"):
            g.check()

    def test_order(self):
        def row(d):
            return dict(
                name=str(d),
                structure=Structure(
                    Lattice.cubic(4 * d), ["C", "C"], [[0, 0, 0], [0.25, 0, 0]]
                ),
                min_distance=d,
                valid=True,
                novel_structure=True,
            )

        pair = [row(0.95), row(1.05)]
        for xs in (pair, pair[::-1]):
            self.assertEqual(
                checked.strict_first(
                    xs, Checked(0.5), {r["name"]: r["name"] for r in xs}
                ),
                1,
            )
            self.assertTrue(pair[1]["strict_first_rep"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
