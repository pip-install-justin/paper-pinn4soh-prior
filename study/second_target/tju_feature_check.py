"""Validates features.py against the PINN4SOH TJU files, row by row, using the raw Zenodo data (record 6405084).

Rows are mapped to raw cycles by foundations/outputs/tju_row_to_raw_cycle.csv. TJU has been read before, so this
check reveals nothing new about a target. Writes outputs/tju_feature_check.csv (per feature) and
outputs/tju_feature_rows.csv.gz (per row, both versions). Trains nothing.

Usage: python tju_feature_check.py FOLDER_WITH_THE_THREE_ZIPS
"""
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "foundations"))
import features as ft
import sohdata as sd

MAP = os.path.join(HERE, "..", "foundations", "outputs", "tju_row_to_raw_cycle.csv")
OUT = os.path.join(HERE, "outputs")


def main(folder):
    os.makedirs(OUT, exist_ok=True)
    m = pd.read_csv(MAP)
    rows = []
    for batch, mb in m.groupby("batch"):
        with zipfile.ZipFile(os.path.join(folder, f"{batch}.zip")) as z:
            names = {n.split("/")[-1]: n for n in z.namelist() if n.endswith(".csv")}
            for fname, mf in mb.groupby("file"):
                pre = pd.read_csv(os.path.join(sd.DATA, "TJU data", batch, fname))
                raw = pd.read_csv(io.TextIOWrapper(z.open(names[fname])))
                cyc = dict(tuple(raw.groupby("cycle number")))
                for row, rc in zip(mf.row, mf.raw_cycle):
                    c = cyc[rc]
                    t = c["time/s"].to_numpy(float)
                    v = c["Ecell/V"].to_numpy(float)
                    i = c["<I>/mA"].to_numpy(float) / 1000
                    q = c["Q charge/mA.h"].to_numpy(float) / 1000
                    f = ft.cycle_features(t, v, i, q, c["control/mA"].to_numpy() > 0,
                                          c["control/V"].to_numpy() > 0, 4.2)
                    rec = {"batch": batch, "file": fname, "row": row}
                    for k, x in zip(ft.NAMES, f):
                        rec[k] = x
                        rec["file " + k] = pre.iloc[row][k]
                    rows.append(rec)
                print(batch, fname, len(mf), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "tju_feature_rows.csv.gz"), index=False)
    summ = []
    for k in ft.NAMES:
        a, b = d[k].to_numpy(), d["file " + k].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        rel = np.abs(a[ok] - b[ok]) / np.maximum(np.abs(b[ok]), 1e-12)
        summ.append({"feature": k, "rows": len(d), "both_finite": int(ok.sum()),
                     "ours_nan": int(np.isnan(a).sum()), "file_nan": int(np.isnan(b).sum()),
                     "share_rel_err_below_1e-6": float(np.mean(rel < 1e-6)),
                     "share_rel_err_below_1e-3": float(np.mean(rel < 1e-3)),
                     "median_rel_err": float(np.median(rel)), "max_rel_err": float(rel.max()),
                     "pearson_r": float(np.corrcoef(a[ok], b[ok])[0, 1]),
                     "median_ratio_ours_to_file": float(np.median(a[ok] / b[ok]))})
    s = pd.DataFrame(summ)
    s.to_csv(os.path.join(OUT, "tju_feature_check.csv"), index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
