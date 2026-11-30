"""Measures dataset facts from the local CSVs and writes a checksum manifest of the data files."""
import csv
import glob
import hashlib
import os

import numpy as np

from sohdata import DATA, LABEL, NOMINAL, PAIRS, dataset_of, drop_nonfinite, read_cell, split_files, upstream_filter

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_manifest(root, name):
    files = sorted(p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True) if os.path.isfile(p))
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "bytes", "sha256"])
        for p in files:
            w.writerow([os.path.relpath(p, root).replace("\\", "/"), os.path.getsize(p), sha(p)])
    print(name, len(files), "files")


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for ds in NOMINAL:
        cells = sorted(os.path.relpath(p, DATA) for p in glob.glob(os.path.join(DATA, f"{ds} data", "**", "*.csv"), recursive=True))
        n, nf, kept, label_only = 0, 0, 0, 0
        cycles, first, last, const = [], [], [], 0
        for r in cells:
            raw = read_cell(r)
            fin = drop_nonfinite(raw)
            d = upstream_filter(raw)
            n += len(raw)
            nf += len(fin)
            kept += len(d)
            s = fin[LABEL]
            lab = (s.mean() - 3 * s.std() > s) | (s.mean() + 3 * s.std() < s)
            label_only += int(lab.sum())
            cycles.append(len(raw))
            first.append(fin[LABEL].iloc[:5].median() / NOMINAL[ds])
            last.append(fin[LABEL].iloc[-5:].median() / NOMINAL[ds])
            const += int((d.drop(columns=LABEL).max() == d.drop(columns=LABEL).min()).sum())
        rows.append({"dataset": ds, "cells": len(cells), "rows": n, "nonfinite_rows": n - nf,
                     "dropped_by_full_life_filter_pct": round(100 * (nf - kept) / nf, 2),
                     "rows_outside_3sigma_on_label_pct": round(100 * label_only / nf, 2),
                     "cycles_min": min(cycles), "cycles_median": int(np.median(cycles)), "cycles_max": max(cycles),
                     "nominal_ah_used": NOMINAL[ds],
                     "start_soh_min": round(min(first), 3), "start_soh_median": round(float(np.median(first)), 3), "start_soh_max": round(max(first), 3),
                     "end_soh_min": round(min(last), 3), "end_soh_median": round(float(np.median(last)), 3), "end_soh_max": round(max(last), 3),
                     "constant_features_after_filter": const})
        print(rows[-1], flush=True)
    with open(os.path.join(OUT, "dataset_facts.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "split_sizes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "source_train_cells", "target_test_cells"])
        for p in PAIRS:
            s, t = p.split("_to_")
            w.writerow([p, len(split_files(s)[0]), len(split_files(t)[1])])
    write_manifest(DATA, "data_manifest.csv")


if __name__ == "__main__":
    main()
