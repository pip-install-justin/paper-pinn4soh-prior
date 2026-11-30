"""Measures short-term SOH scatter in each cell: the RMS gap between a cell's SOH and its own rolling median (11 cycles).

Gives a data-based lower bound for the practical margin, since a smaller RMSE gap is within cycle-to-cycle scatter.
Reads XJTU, MIT and HUST only. TJU stays untouched. Writes outputs/noise_floor.csv.
"""
import csv
import os

import numpy as np
import pandas as pd

import sohdata as sd

WINDOW = 11


def main():
    rows = []
    for ds in ("XJTU", "MIT", "HUST"):
        train, test = sd.split_files(ds)
        for rel in train + test:
            y = pd.Series(sd.soh(sd.drop_nonfinite(sd.read_cell(rel)), ds))
            gap = (y - y.rolling(WINDOW, center=True).median()).dropna()
            rows.append(dict(dataset=ds, cell=rel, rows=len(y), noise_rms=float(np.sqrt((gap ** 2).mean())), noise_mad=float(1.4826 * gap.abs().median())))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "noise_floor.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for ds in ("XJTU", "MIT", "HUST"):
        r = np.array([x["noise_rms"] for x in rows if x["dataset"] == ds])
        m = np.array([x["noise_mad"] for x in rows if x["dataset"] == ds])
        print(f"{ds}: cells {len(r)} rms median {np.median(r):.5f} p90 {np.percentile(r, 90):.5f} max {r.max():.5f} | robust median {np.median(m):.5f} p90 {np.percentile(m, 90):.5f}")


if __name__ == "__main__":
    main()
