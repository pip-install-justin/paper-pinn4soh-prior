"""Post hoc, added after explore_v1 results: near-no-op perturbations of `none` as placebos for the prior's effect.

Weight decay 1e-6 and smooth_generic at beta 0.002 barely change training, so their gap to `none` shows how much a small change
to the training path alone moves TJU error. Uses explore_v1/outputs/cells.csv; writes outputs/placebo.csv.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_explore as ae
import posthoc as ph

cells = pd.read_csv(os.path.join(ae.OUT, "cells.csv"))
cells = cells[cells.rmse.notna()]
groups = ae.groups_of()
pairs = [("abs_nom:weight_decay_1e-06", "abs_nom:none", "placebo: weight decay 1e-6 vs none"),
         ("abs_nom:smooth_generic_0.002", "abs_nom:none", "placebo: smooth beta 0.002 vs none"),
         ("abs_nom:both", "abs_nom:none", "H1 as rerun here"),
         ("abs_nom:both", "abs_nom:weight_decay_1e-06", "both vs weight decay 1e-6"),
         ("abs_nom:both", "abs_nom:smooth_generic_0.002", "both vs smooth beta 0.002")]
out = pd.DataFrame([ph.contrast(cells, groups, a, b, "rmse", label) for a, b, label in pairs])
# Severe cases: run-batch mean RMSE over 0.25, the lower absolute threshold in the main test's post hoc analysis (posthoc.py).
runs = cells[cells.variant.isin(["abs_nom:both", "abs_nom:none", "abs_nom:weight_decay_1e-06", "abs_nom:smooth_generic_0.002"])]
rb = runs.groupby(["variant", "source", "draw", "seed", "target"]).rmse.mean().reset_index()
severe = rb.assign(severe=rb.rmse > 0.25).groupby(["variant", "source"]).severe.sum().unstack()
out.to_csv(os.path.join(ae.OUT, "placebo.csv"), index=False)
severe.to_csv(os.path.join(ae.OUT, "placebo_severe.csv"))
print(out[["label", "estimate", "low", "high", "est_XJTU", "est_MIT", "est_HUST", "median_run"]].round(4).to_string())
print(severe.to_string())
