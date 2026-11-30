"""Recompute the contrasts of the later stages from their saved per-cell files, with no data, no PINN4SOH and no
training, and compare them with the saved results. Uses the frozen analysis code unchanged; writes nothing in the
repository.

  exploratory/     explore_v1/outputs/cells.csv       -> contrasts.csv
  second_target/   second_v1/outputs/cells.csv.gz     -> planned.csv, secondary.csv
  followup/        followup_v1/outputs/cells.csv.gz   -> contrasts.csv
  eq8/             eq8_v1/outputs/cells.csv.gz, with the follow-up partners -> contrasts.csv
  dropout/         dropout_v1/outputs/cells.csv.gz, with follow-up and eq8 partners -> contrasts.csv
  protocols_seeds/ protocols_v1/results.jsonl         -> contrasts.csv (analyze_protocols.py, into a temporary folder)
  protocols_seeds/ seeds_v1/outputs/cells.csv.gz, with the follow-up's both and none -> contrasts.csv

Usage: python reanalyze_later_stages.py      (needs numpy, pandas, scipy; several minutes on one core)
"""
import contextlib
import importlib.util
import io
import os
import sys
import tempfile

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import numpy as np
import pandas as pd

RED = os.path.dirname(os.path.abspath(__file__))
for sub in ("confirmatory", "second_target"):
    sys.path.insert(0, os.path.join(RED, sub))
sys.argv = sys.argv[:1]  # the frozen modules read an optional tag from argv; use their defaults


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RED, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def groups_from(cells):
    g = cells[["target", "cell", "group"]].drop_duplicates()
    return {(t, int(c)): grp for t, c, grp in g.itertuples(index=False)}


def compare(name, new, saved_path, key=("label",)):
    old = pd.read_csv(saved_path)
    cols = [c for c in ("estimate", "low", "high", "p", "holm_p") if c in new.columns and c in old.columns]
    diff = max(float(np.nanmax(np.abs(new[c].to_numpy(float) - old[c].to_numpy(float)))) for c in cols)
    same_labels = new[list(key)].astype(str).values.tolist() == old[list(key)].astype(str).values.tolist()
    print(f"{name}: {len(new)} contrasts, labels match: {same_labels}, largest difference in {cols}: {diff:.3g}")
    return diff


def main():
    worst = 0.0
    ae = load("analyze_explore", os.path.join("exploratory", "analyze_explore.py"))
    cells = pd.read_csv(os.path.join(RED, "exploratory", "explore_v1", "outputs", "cells.csv"), low_memory=False)
    cells = cells[cells.cell.notna()].copy()
    cells["cell"] = cells.cell.astype(int)
    worst = max(worst, compare("exploratory", ae.contrasts(cells, groups_from(cells)),
                               os.path.join(RED, "exploratory", "explore_v1", "outputs", "contrasts.csv")))

    a2 = load("analyze_second", os.path.join("second_target", "analyze_second.py"))
    cells = pd.read_csv(os.path.join(RED, "second_target", "second_v1", "outputs", "cells.csv.gz"), low_memory=False)
    groups = groups_from(cells)
    out = os.path.join(RED, "second_target", "second_v1", "outputs")
    worst = max(worst, compare("second target, planned", a2.planned(cells, groups), os.path.join(out, "planned.csv")))
    worst = max(worst, compare("second target, secondary", a2.secondary(cells, groups), os.path.join(out, "secondary.csv")))

    af = load("analyze_followup", os.path.join("followup", "analyze_followup.py"))
    follow = pd.read_csv(os.path.join(RED, "followup", "followup_v1", "outputs", "cells.csv.gz"), low_memory=False)
    worst = max(worst, compare("follow-up", af.contrasts(follow, groups_from(follow)),
                               os.path.join(RED, "followup", "followup_v1", "outputs", "contrasts.csv")))

    a8 = load("analyze_eq8", os.path.join("eq8", "analyze_eq8.py"))
    eq8 = pd.read_csv(os.path.join(RED, "eq8", "eq8_v1", "outputs", "cells.csv.gz"), low_memory=False)
    keep = {"none", "none_si", "both", "both_si", "ft:none_si:noprior:eval", "ft:none:noprior:eval"}  # as analyze_eq8.main
    cells = pd.concat([eq8, follow[follow.variant.isin(keep)]], ignore_index=True)
    worst = max(worst, compare("Eq. 8", a8.contrasts(cells, groups_from(cells)),
                               os.path.join(RED, "eq8", "eq8_v1", "outputs", "contrasts.csv")))

    ad = load("analyze_dropout", os.path.join("dropout", "analyze_dropout.py"))
    new = pd.read_csv(os.path.join(RED, "dropout", "dropout_v1", "outputs", "cells.csv.gz"), low_memory=False)
    old = pd.concat([follow, eq8], ignore_index=True)
    cells = pd.concat([new, old[old.variant.isin(ad.PUBLISHED)]], ignore_index=True)  # as analyze_dropout.main
    worst = max(worst, compare("dropout", ad.contrasts(cells, groups_from(cells)),
                               os.path.join(RED, "dropout", "dropout_v1", "outputs", "contrasts.csv")))

    ap = load("analyze_protocols", os.path.join("protocols_seeds", "analyze_protocols.py"))
    with tempfile.TemporaryDirectory() as tmp:
        ap.OUT = tmp
        with contextlib.redirect_stdout(io.StringIO()):
            ap.main()  # recomputes everything from results.jsonl
        new = pd.read_csv(os.path.join(tmp, "contrasts.csv"))
    worst = max(worst, compare("protocols", new, os.path.join(RED, "protocols_seeds", "protocols_v1", "outputs", "contrasts.csv"),
                               key=("protocol", "contrast", "unit")))

    asd = load("analyze_seeds", os.path.join("protocols_seeds", "analyze_seeds.py"))
    seeds = pd.read_csv(os.path.join(RED, "protocols_seeds", "seeds_v1", "outputs", "cells.csv.gz"), low_memory=False)
    groups = groups_from(follow)  # the same target cells as the follow-up
    both = pd.concat([seeds, follow[follow.variant.isin(["both", "none"])][seeds.columns]], ignore_index=True)  # as analyze_seeds.main
    rows = asd.contrasts(seeds, groups, "new seeds") + asd.contrasts(both, groups, "new and earlier seeds")
    worst = max(worst, compare("more seeds", pd.DataFrame(rows),
                               os.path.join(RED, "protocols_seeds", "seeds_v1", "outputs", "contrasts.csv")))
    print(f"largest difference overall: {worst:.3g}")


if __name__ == "__main__":
    main()
