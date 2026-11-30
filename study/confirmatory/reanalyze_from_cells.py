"""Reruns the planned analysis from the deposited cells.csv and baselines.csv, without the raw predictions, and compares it with the frozen tests.

analyze.py itself is frozen and always reads the raw predictions, so this calls its functions rather than changing it. The mixed model and H5 come out too.

Usage: python reanalyze_from_cells.py [--outputs confirmatory_v1/outputs]   (writes nothing, and prints the largest gap to tests.csv and secondary.csv)
"""
import argparse
import json
import os
import sys

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze as an
import design as dn


def gap(new, old):
    keys = ["test", "targets"]
    m = new.merge(old, on=keys, suffixes=("", "_old"), how="outer", indicator=True)
    cols = ["estimate", "low", "high", "p"]
    return dict(rows=len(m), unmatched=int((m._merge != "both").sum()), largest=float(max(np.nanmax(np.abs(m[c] - m[f"{c}_old"])) for c in cols)), verdicts_differ=int((m.verdict != m.verdict_old).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=os.path.join(HERE, "confirmatory_v1", "outputs"))
    a = ap.parse_args()
    read = lambda n: pd.read_csv(os.path.join(a.outputs, n), low_memory=False, float_precision="round_trip", keep_default_na=True)
    cells = read("cells.csv")
    cells["option"] = cells.option.fillna("")
    cells["group"] = cells.group.astype(str)
    base = read("baselines.csv")
    table, adjusted = an.analyze(cells, base, expected_runs=len(dn.SOURCES) * dn.DRAWS * dn.SEEDS_PER_DRAW)
    print("tests.csv:", gap(table, read("tests.csv")), flush=True)
    with open(os.path.join(a.outputs, "primary.json")) as f:
        frozen = json.load(f)
    print("final results match:", {k: v["final"] for k, v in adjusted.items()} == {k: v["final"] for k, v in frozen.items()}, flush=True)
    print("secondary.csv:", gap(an.secondary(cells, base), read("secondary.csv")), flush=True)
    print("mixed model:", an.mixed_model(cells), flush=True)


if __name__ == "__main__":
    main()
