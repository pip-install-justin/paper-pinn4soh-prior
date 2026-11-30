"""Pipeline tests. Run from this folder: python -m unittest test_pipeline -v

Tests named test_lookahead_* record known look-ahead in the upstream pipeline, so that it stays explicit.
"""
import argparse
import os
import sys
import unittest

import numpy as np

import baselines as bl
import sohdata as sd

XCELL = os.path.join("XJTU data", "2C_battery-1.csv")


class Splits(unittest.TestCase):
    def test_no_cell_in_both_train_and_test(self):
        for pair in sd.PAIRS:
            s, t = pair.split("_to_")
            self.assertFalse(set(sd.split_files(s)[0]) & set(sd.split_files(t)[1]), pair)


class Replication(unittest.TestCase):
    def test_scaling_matches_upstream_loader(self):
        sys.path.insert(0, sd.PIN)
        cwd = os.getcwd()
        os.chdir(sd.PIN)
        try:
            from dataloader.dataloader import DF
            args = argparse.Namespace(normalization_method="min-max", log_dir=None, save_folder=None, batch_size=256)
            up = DF(args).read_one_csv(os.path.join("data", XCELL), nominal_capacity=2.0)
        finally:
            os.chdir(cwd)
        mine = sd.scale_full_life(sd.upstream_filter(sd.read_cell(XCELL)))
        np.testing.assert_allclose(mine, up.iloc[:, :-1].values, atol=1e-9)


class NoFutureData(unittest.TestCase):
    def setUp(self):
        self.df = sd.drop_nonfinite(sd.read_cell(XCELL))
        self.early = self.df.iloc[:len(self.df) // 2]

    def test_source_range_ignores_the_target(self):
        train = [sd.features(sd.drop_nonfinite(sd.read_cell(r))) for r in sd.split_files("XJTU_2C")[0]]
        lo, hi = sd.fit_range(train)
        x_full = sd.scale_range(sd.features(self.df).values, lo, hi)
        x_early = sd.scale_range(sd.features(self.early).values, lo, hi)
        self.assertTrue(np.isfinite(x_full).all())
        np.testing.assert_array_equal(x_full[:len(self.early)], x_early)

    def test_first_k_ignores_later_rows(self):
        np.testing.assert_array_equal(sd.scale_first_k(self.df, 20)[:len(self.early)], sd.scale_first_k(self.early, 20))

    def test_cleaning_ignores_labels_and_future(self):
        changed = self.df.copy()
        changed[sd.LABEL] = changed[sd.LABEL] * 0.5
        changed.iloc[-1, 0] = 1e6
        self.assertEqual(len(sd.drop_nonfinite(changed)), len(self.df))

    def test_all_rows_keeps_every_finite_row(self):
        c, _ = sd.all_rows([XCELL], "XJTU")
        self.assertEqual(len(c), len(self.df))

    def test_lookahead_full_life_scaling_changes_early_rows(self):
        a = sd.scale_full_life(self.df)[:len(self.early)]
        b = sd.scale_full_life(self.early)
        self.assertFalse(np.allclose(a, b))

    def test_lookahead_filter_depends_on_future_labels(self):
        cut = len(self.early)
        full = sd.upstream_filter(self.df)[sd.CYCLE].values
        early = sd.upstream_filter(self.early)[sd.CYCLE].values
        self.assertFalse(np.array_equal(full[full < cut], early))


class Scaling(unittest.TestCase):
    def test_bounds_map_to_minus_one_and_one(self):
        x = sd.scale_range(np.array([[0.0], [5.0], [10.0], [20.0]]), np.array([0.0]), np.array([10.0]))
        np.testing.assert_allclose(x.ravel(), [-1, 0, 1, 3])

    def test_constant_column_is_finite(self):
        x = sd.scale_range(np.array([[3.0], [3.0]]), np.array([3.0]), np.array([3.0]))
        self.assertTrue(np.isfinite(x).all())


class Nominal(unittest.TestCase):
    def test_nominal_capacity_gives_plausible_starting_soh(self):
        for ds in sd.NOMINAL:
            root = os.path.join(sd.DATA, f"{ds} data")
            rels = []
            for dp, _, fs in os.walk(root):
                rels += [os.path.relpath(os.path.join(dp, f), sd.DATA) for f in fs if f.endswith(".csv")]
            start = [np.median(sd.soh(sd.drop_nonfinite(sd.read_cell(r)), ds)[:5]) for r in rels[:20]]
            self.assertTrue(0.8 < np.median(start) < 1.15, (ds, np.median(start)))


class Baselines(unittest.TestCase):
    def setUp(self):
        self.c = np.arange(1.0, 500.0)

    def test_constant(self):
        y = 1 - 1e-4 * self.c
        self.assertAlmostEqual(float(bl.fit_constant(self.c, y)(np.array([9e9]))[0]), float(y.mean()))

    def test_linear_recovers_line(self):
        g = bl.fit_linear(self.c, 1 - 1e-4 * self.c)
        self.assertAlmostEqual(float(g(np.array([1000.0]))[0]), 0.9, places=6)

    def test_sqrt_recovers_curve(self):
        g = bl.fit_sqrt(self.c, 1 - 1e-3 * np.sqrt(self.c))
        self.assertAlmostEqual(float(g(np.array([900.0]))[0]), 0.97, places=6)

    def test_exp_fits_curve(self):
        g = bl.fit_exp(self.c, 0.2 * np.exp(-0.01 * self.c) + 0.8)
        self.assertLess(bl.rmse(g(self.c), 0.2 * np.exp(-0.01 * self.c) + 0.8), 1e-3)


if __name__ == "__main__":
    unittest.main()
