"""Checks every preprocessed TJU label against the raw Zenodo data (record 6405084), and maps rows to raw cycle numbers.

For each raw cell, the discharge capacity of a cycle is the largest "Q discharge/mA.h" in that cycle. Each preprocessed
label (capacity, Ah) is matched in order to the next raw cycle within 0.5 mAh. Trains nothing.

Usage: python tju_raw_check.py FOLDER_WITH_THE_THREE_ZIPS
"""
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sohdata as sd

TOL_AH = 0.0005
BATCHES = ["Dataset_1_NCA_battery", "Dataset_2_NCM_battery", "Dataset_3_NCM_NCA_battery"]


def raw_capacity(z, name):
    with z.open(name) as f:
        d = pd.read_csv(io.TextIOWrapper(f), usecols=["Q discharge/mA.h", "cycle number"])
    s = d.groupby("cycle number")["Q discharge/mA.h"].max() / 1000
    return s.index.values, s.values


def match(labels, raw):
    """In-order match of each label to a raw cycle. Returns the raw position per label, or -1."""
    pos, j = [], 0
    for v in labels:
        k = j
        while k < len(raw) and abs(raw[k] - v) > TOL_AH:
            k += 1
        if k < len(raw):
            pos.append(k)
            j = k + 1
        else:
            pos.append(-1)
    return np.array(pos)


def main():
    folder = sys.argv[1]
    rows, maps = [], []
    for b in BATCHES:
        z = zipfile.ZipFile(os.path.join(folder, f"{b}.zip"))
        for name in sorted(n for n in z.namelist() if n.endswith(".csv")):
            f = os.path.basename(name)
            pre = pd.read_csv(os.path.join(sd.DATA, "TJU data", b, f))
            cyc, cap = raw_capacity(z, name)
            pos = match(pre[sd.LABEL].values, cap)
            ok = pos >= 0
            diff = np.abs(cap[pos[ok]] - pre[sd.LABEL].values[ok])
            raw_cycle = np.where(ok, cyc[np.maximum(pos, 0)], np.nan)
            gaps = np.diff(raw_cycle[ok]) if ok.sum() > 1 else np.array([1.0])
            rows.append(dict(batch=b, file=f, rows=len(pre), raw_cycles=len(cap), matched=int(ok.sum()), unmatched=int((~ok).sum()),
                             max_abs_diff_mAh=float(diff.max() * 1000) if ok.any() else np.nan, first_raw_cycle=float(np.nanmin(raw_cycle)) if ok.any() else np.nan,
                             last_raw_cycle=float(np.nanmax(raw_cycle)) if ok.any() else np.nan, skipped_cycles=int((gaps - 1).clip(0).sum()),
                             largest_gap=float(gaps.max()), raw_first_capacity=float(cap[0]), raw_last_capacity=float(cap[-1])))
            maps.append(pd.DataFrame(dict(batch=b, file=f, row=np.arange(len(pre)), raw_cycle=raw_cycle)))
            print(b, f, rows[-1]["rows"], rows[-1]["raw_cycles"], rows[-1]["matched"], round(rows[-1]["max_abs_diff_mAh"], 4), flush=True)
    out = os.path.join(HERE, "outputs")
    os.makedirs(out, exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "tju_raw_label_check.csv"), index=False)
    pd.concat(maps).to_csv(os.path.join(out, "tju_row_to_raw_cycle.csv"), index=False)
    print("cells", len(t), "all labels matched in", int((t.unmatched == 0).sum()), "| labels unmatched", int(t.unmatched.sum()), "of", int(t.rows.sum()),
          "| largest difference mAh", round(float(t.max_abs_diff_mAh.max()), 4), "| skipped raw cycles", int(t.skipped_cycles.sum()), "| raw cycles", int(t.raw_cycles.sum()))


if __name__ == "__main__":
    main()
