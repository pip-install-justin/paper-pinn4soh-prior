"""Tests the design, the analysis on made-up data, and that training matches the pilot's code path.

Reads no real TJU file. Run with one thread: python -m unittest test_confirmatory
"""
import os

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PILOT_SLEEP_SHARE="0")

import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd

import analyze as an
import design as dn
import sweep as sw
from design import sd


class Design(unittest.TestCase):
    def test_job_count_and_unique_ids(self):
        j = dn.jobs()
        self.assertEqual(len(j), 3 * 5 * 4 * (6 * 2 + 13 + 2 + 2 * 2))
        self.assertEqual(len({dn.job_id(x) for x in j}), len(j))

    def test_seeds_are_fresh(self):
        self.assertEqual(sorted({x["seed"] for x in dn.jobs()}), list(range(1001, 1021)))

    def test_draws_equal_size_fixed_and_exclude_test_cells(self):
        for s in dn.SOURCES:
            test = set(sd.split_files(s)[1])
            for d in range(dn.DRAWS):
                c = dn.draw_cells(s, d)
                self.assertEqual(len(set(c)), dn.SOURCE_CELLS)
                self.assertEqual(c, dn.draw_cells(s, d))
                self.assertFalse(test & set(c))
        self.assertGreater(len({tuple(dn.draw_cells("MIT", d)) for d in range(dn.DRAWS)}), 1)

    def test_stand_in_tju_nominal_by_folder(self):
        with tempfile.TemporaryDirectory() as d:
            for b in dn.TJU_NOMINAL:
                os.makedirs(os.path.join(d, b))
                open(os.path.join(d, b, "a.csv"), "w").close()
            t = dn.targets(d)
        self.assertEqual([t[f"TJU_{i}"][0][1] for i in (1, 2, 3)], [3.5, 3.5, 2.5])

    def test_cell_groups(self):
        self.assertEqual(dn.cell_group("TJU_1", "x/CY25-05_1-#7.csv"), "CY25-05_1")
        self.assertEqual(dn.cell_group("XJTU", os.path.join("XJTU data", "Sim_satellite_battery-8.csv")), "Sim_satellite")
        self.assertEqual(dn.cell_group("MIT", os.path.join("MIT data", "2017-05-12", "2017-05-12_battery-10.csv")), "2017-05-12")
        self.assertEqual(dn.cell_group("HUST", os.path.join("HUST data", "9-8.csv")), "9")


TEST_VARIANTS = ["both", "none", "mono_only", "wrong_direction", "weight_decay", "smooth_generic"]


def made_up(effect=-0.02, cells=24, noise=0.002, seed_noise=0.0, source_effect=None, oor_effect=0.02):
    """A planted result: every variant is level plus noise, and `both` is lower by `effect`."""
    rng = np.random.default_rng(1)
    rows = []
    source_effect = source_effect or {}
    for target in ("TJU_1", "TJU_2", "XJTU"):
        levels = {c: rng.uniform(0.04, 0.08) for c in range(cells)}
        oors = {c: rng.uniform(0, 1) for c in range(cells)}
        for source in dn.SOURCES:
            for draw in range(3):
                for seed in range(3):
                    shift = rng.normal(0, seed_noise) if seed_noise else 0.0
                    for cell in range(cells):
                        for rung, variant in [("source_clip", v) for v in TEST_VARIANTS] + [("full_life", "both")]:
                            e = source_effect.get(source, effect) if variant == "both" else (0.5 * effect if variant == "mono_only" else 0.0)
                            r = levels[cell] + e + rng.normal(0, noise) + (shift if variant == "both" else 0.0) - (0.01 if rung == "full_life" else 0.0)
                            if variant == "both" and rung == "source_clip":
                                r += oor_effect * oors[cell]
                            rows.append(dict(source=source, draw=draw, seed=seed, target=target, cell=cell, group=f"g{cell % 4}", rung=rung, variant=variant, option="",
                                             rmse=r, oor=oors[cell], life=100 + rng.integers(100)))
    frame = pd.DataFrame(rows)
    base = frame[frame.variant == "none"].groupby(["source", "draw", "target", "cell"]).rmse.mean().reset_index()
    base["chosen"], base["target_best"] = base.rmse + 0.03, base.rmse + 0.03
    return frame, base.drop(columns="rmse")


class Analysis(unittest.TestCase):
    def test_interval_includes_training_randomness(self):
        """Seed noise that is shared across cells must widen the interval."""
        quiet, _ = made_up(oor_effect=0.0)
        loud, _ = made_up(seed_noise=0.02, oor_effect=0.0)
        d = lambda c: (an.pick(c, "source_clip", "both") - an.pick(c, "source_clip", "none")).dropna()
        tju = lambda s: s[an.is_tju(s.index.get_level_values("target"))]
        a = an.hierarchical(tju(d(quiet)), an.group_map(quiet), n=500)
        b = an.hierarchical(tju(d(loud)), an.group_map(loud), n=500)
        self.assertGreater(b["high"] - b["low"], 3 * (a["high"] - a["low"]))
        self.assertEqual(a["runs"], 27)
        self.assertEqual(a["groups"], 8)

    def test_interval_reflects_few_groups(self):
        """Cells sharing a group move together, so few groups must give a wider interval than many."""
        rng = np.random.default_rng(0)
        idx = pd.MultiIndex.from_product([["S"], [0, 1], [0, 1], ["TJU_1"], range(40)], names=an.KEYS)
        shared = np.repeat(rng.normal(0, 0.02, 4), 10)
        s = pd.Series(np.tile(shared + rng.normal(0, 0.001, 40), 4), index=idx)
        few = an.hierarchical(s, {("TJU_1", c): f"g{c // 10}" for c in range(40)}, n=500)
        many = an.hierarchical(s, {("TJU_1", c): f"g{c}" for c in range(40)}, n=500)
        self.assertGreater(few["high"] - few["low"], 1.5 * (many["high"] - many["low"]))

    def test_verdicts(self):
        self.assertEqual(an.verdict(dict(estimate=-0.02, low=-0.03, high=-0.01)), "supported")
        self.assertEqual(an.verdict(dict(estimate=-0.001, low=-0.002, high=0.001)), "equivalent within margin")
        self.assertEqual(an.verdict(dict(estimate=0.02, low=0.01, high=0.03)), "reversed")
        self.assertEqual(an.verdict(dict(estimate=-0.002, low=-0.02, high=0.01)), "inconclusive")
        self.assertNotEqual(an.verdict(dict(estimate=-0.001, low=-0.0015, high=-0.0005)), "supported")

    def test_holm(self):
        np.testing.assert_allclose(an.holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])

    def test_partial_spearman_removes_a_shared_cause(self):
        rng = np.random.default_rng(0)
        z = rng.normal(size=500)
        x, y = z + rng.normal(0, 0.2, 500), z + rng.normal(0, 0.2, 500)
        self.assertLess(abs(an.partial_spearman(x, y, z)), 0.15)
        self.assertGreater(an.partial_spearman(x, x + rng.normal(0, 0.1, 500), z), 0.5)

    def test_cell_metrics_and_fade_outcomes(self):
        cycle = np.arange(0, 300)
        y = np.linspace(1.0, 0.7, 300)
        m = an.cell_metrics(y - 0.01, dict(cycle=cycle, y=y, oor=np.zeros(300)), q90=0.02)
        self.assertAlmostEqual(m["rmse"], 0.01, places=5)
        self.assertEqual(m["covered"], 1.0)
        self.assertEqual(m["mono_violation"], 0.0)
        self.assertEqual(m["life"], 200)
        self.assertAlmostEqual(m["rmse_offset"], 0.0, places=5)
        self.assertAlmostEqual(m["tracking_r"], 1.0, places=5)
        self.assertAlmostEqual(m["spread_ratio"], 1.0, places=5)
        self.assertEqual(m["fade90_state"], an.BOTH)
        self.assertIsNone(an.cell_metrics(y[:50], dict(cycle=cycle[:50], y=y[:50], oor=np.zeros(50))))

    def test_a_flat_model_counts_as_a_miss_and_is_not_dropped(self):
        cycle = np.arange(0, 300)
        y = np.linspace(1.0, 0.7, 300)
        m = an.cell_metrics(np.full(300, 0.9), dict(cycle=cycle, y=y, oor=np.zeros(300)))
        self.assertEqual(m["fade90_state"], an.MISS)
        self.assertGreater(m["fade90_err"], 0)
        self.assertAlmostEqual(m["tracking_r"] if not np.isnan(m["tracking_r"]) else 0.0, 0.0)
        flat = np.full(300, 0.95)
        m2 = an.cell_metrics(np.linspace(1.0, 0.7, 300), dict(cycle=cycle, y=flat, oor=np.zeros(300)))
        self.assertEqual(m2["fade85_state"], an.FALSE_ALARM)
        m3 = an.cell_metrics(flat, dict(cycle=cycle, y=flat, oor=np.zeros(300)))
        self.assertEqual(m3["fade90_state"], an.NEITHER)

    def test_analysis_recovers_a_planted_result(self):
        cells, base = made_up()
        table, adjusted = an.analyze(cells, base, n=300)
        tju = table[table.targets == "TJU"].set_index("test")
        self.assertEqual(tju.loc["H1 both vs none", "verdict"], "supported")
        self.assertEqual(adjusted["H1"]["final"], "supported")
        self.assertLess(tju.loc["H2 full_life vs clipped, both", "estimate"], 0)
        self.assertLess(tju.loc["H3 both vs baseline chosen on source validation", "estimate"], -0.005)
        self.assertEqual(tju.loc["H5 coverage, partial Spearman within batch", "verdict"], "supported")
        self.assertEqual(set(adjusted), {"H1", "H2", "H3", "H4a", "H4b", "H4c", "H5"})
        self.assertIn("seen cross-dataset", set(table.targets))

    def test_a_wrong_direction_result_is_never_supported(self):
        cells, base = made_up(effect=0.03)
        table, adjusted = an.analyze(cells, base, n=300)
        self.assertEqual(table[(table.targets == "TJU") & table.test.str.startswith("H1")].iloc[0]["verdict"], "reversed")
        self.assertEqual(adjusted["H1"]["final"], "not supported")
        self.assertEqual(adjusted["H1"]["holm_p"], 1.0)
        self.assertEqual(adjusted["H4c"]["final"], "not supported")

    def test_one_sources_failures_cannot_decide_h1(self):
        """A large effect in XJTU alone moves the pooled mean, while the other two sources point the other way."""
        cells, base = made_up(effect=0.002, source_effect={"XJTU": -0.15}, oor_effect=0.0)
        table, adjusted = an.analyze(cells, base, n=300)
        h1 = table[(table.targets == "TJU") & table.test.str.startswith("H1")].iloc[0]
        self.assertEqual(h1["verdict"], "supported")
        self.assertFalse(h1["agrees"])
        self.assertEqual(adjusted["H1"]["final"], "source-dependent")

    def test_too_many_failed_runs_block_a_supported_result(self):
        cells, base = made_up()
        _, adjusted = an.analyze(cells, base, n=300, expected_runs=100)
        self.assertEqual(adjusted["H1"]["final"], "not supported")

    def test_h5_ignores_a_difference_between_batches(self):
        """Batches differ in both error and out-of-range share, with no association inside a batch."""
        cells, _ = made_up(oor_effect=0.0)
        rng = np.random.default_rng(2)
        cells = cells.copy()
        is_two = cells.target == "TJU_2"
        cells.loc[is_two, "oor"] += 2.0
        cells.loc[is_two & (cells.variant == "both"), "rmse"] += 0.1
        r = an.coverage_test(cells, rng=rng, n=300)
        self.assertEqual(r["verdict"], "not supported")
        self.assertLess(abs(r["estimate"]), 0.3)
        self.assertEqual(r["cells"], 48)

    def test_tuned_uses_source_validation_only(self):
        cells = pd.DataFrame([dict(source="S", draw=0, seed=1, target="TJU_1", cell=0, group="g", rung="source_clip", variant=v, option="", rmse=e)
                              for v, e in (("both", 0.5), ("weak", 0.1))])
        runs = pd.DataFrame([dict(source="S", draw=0, seed=1, rung="source_range", option="", variant="both", best_valid=0.001),
                             dict(source="S", draw=0, seed=1, rung="source_range", option="", variant="weak", best_valid=0.002)])
        out, chosen = an.add_tuned(cells, runs)
        self.assertEqual(chosen, {"both": 1})
        self.assertEqual(out[out.variant == "tuned"].rmse.iloc[0], 0.5)


class Environment(unittest.TestCase):
    def test_changed_environment_stops_a_resume(self):
        with tempfile.TemporaryDirectory() as d:
            sw.check_environment(d, False)
            sw.check_environment(d, False)
            path = os.path.join(d, "environment.json")
            with open(path, "w") as f:
                f.write('{"cpu": "another"}')
            with self.assertRaises(SystemExit):
                sw.check_environment(d, False)
            sw.check_environment(d, True)


class Training(unittest.TestCase):
    """Short real runs on a small XJTU pair. Numbers from these are checks only."""

    @classmethod
    def setUpClass(cls):
        cls.out = tempfile.mkdtemp()
        cls.frames = [sd.upstream_filter(sd.read_cell(r)) for r in sd.split_files("XJTU_2C")[0]]
        cls.lo, cls.hi = sd.fit_range([sd.features(f) for f in cls.frames])
        entries = [(r, 2.0) for r in sd.split_files("XJTU_3C")[1]]
        cls.targets = {"T": sw.load_target(entries, cls.lo, cls.hi)}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out, ignore_errors=True)

    def run_one(self, variant, name, rung="source_range", seed=1, option=""):
        return sw.train_and_predict(self.frames, "XJTU", rung, variant, seed, 25, os.path.join(self.out, name), self.targets, self.lo, self.hi, option)

    def test_matches_controls_code_path(self):
        rec = sw.controls.run("XJTU_2C_to_XJTU_3C", "both", 1, 25, self.out, {})
        p = np.load(os.path.join(self.out, "runs", "XJTU_2C_to_XJTU_3C", "both", "seed_1", "pred_label.npy")).ravel()
        n = rec["rows"]
        got, info = self.run_one("both", "a")
        np.testing.assert_allclose(got["T__raw"], p[:n], atol=1e-5)
        np.testing.assert_allclose(got["T__clip"], p[n:2 * n], atol=1e-5)
        self.assertGreater(info["best_valid"], 0)

    def test_copy_u_t_matches_mono_only(self):
        np.testing.assert_allclose(self.run_one("copy_u_t", "b")[0]["T__raw"], self.run_one("mono_only", "c")[0]["T__raw"], atol=1e-6)

    def test_first_k_and_options_run(self):
        self.assertEqual(set(self.run_one("both", "d", rung="first_k_10")[0]), {"T__raw"})
        self.assertEqual(set(self.run_one("none", "e", option="val_by_cell")[0]), {"T__raw", "T__clip"})

    def test_feature_models_run_and_are_repeatable(self):
        for v in dn.FEATURE_MODELS:
            a, info = sw.fit_feature_model(self.frames, "XJTU", "source_range", v, 1, self.targets, self.lo, self.hi)
            b, _ = sw.fit_feature_model(self.frames, "XJTU", "source_range", v, 1, self.targets, self.lo, self.hi)
            np.testing.assert_array_equal(a["T__clip"], b["T__clip"])
            self.assertEqual(set(a), {"T__raw", "T__clip"})
            self.assertGreater(info["best_valid"], 0)

    def test_non_finite_predictions_are_a_failure(self):
        with self.assertRaises(ValueError):
            sw.target_predictions(lambda x: np.full(len(x), np.nan), self.targets, "source_range", self.lo, self.hi)


if __name__ == "__main__":
    unittest.main()
