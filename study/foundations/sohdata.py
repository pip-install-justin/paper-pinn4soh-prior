"""Data handling. Replicates the upstream PINN4SOH pipeline, and adds versions that use no future data.

Upstream pipeline: a full-life 3-sigma row filter that includes the label, then per-cell full-life min-max
scaling of every input including cycle index. Both use a cell's future, so they are kept here only to
reproduce the upstream setting and compare with it.
"""
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PIN = os.path.join(BASE, "PINN4SOH")
DATA = os.path.join(PIN, "data")
NOMINAL = {"XJTU": 2.0, "MIT": 1.1, "HUST": 1.1}
LABEL = "capacity"
CYCLE = "cycle index"
PAIRS = ["XJTU_2C_to_XJTU_2C", "XJTU_2C_to_XJTU_3C", "XJTU_2C_to_XJTU_R2.5", "XJTU_to_MIT", "MIT_to_XJTU", "MIT_to_HUST"]


def dataset_of(key):
    return key.split("_")[0]


def split_files(key):
    """Train and test files, by a fixed rule on file names. Paths are relative to DATA."""
    ds = dataset_of(key)
    root = os.path.join(DATA, f"{ds} data")
    train, test = [], []
    if ds == "XJTU":
        batch = key.split("_")[1] if "_" in key else None
        for f in sorted(os.listdir(root)):
            if batch and batch not in f:
                continue
            (test if "4" in f or "8" in f else train).append(os.path.join(f"{ds} data", f))
    elif ds == "MIT":
        for sub in sorted(os.listdir(root)):
            d = os.path.join(root, sub)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                if f.endswith(".csv"):
                    fid = int(f.split("-")[-1].split(".")[0])
                    (test if fid % 5 == 0 else train).append(os.path.join(f"{ds} data", sub, f))
    elif ds == "HUST":
        ids = [f"{i}-4" for i in range(1, 11)] + [f"{i}-8" for i in range(1, 11)]
        for f in sorted(os.listdir(root)):
            if f.endswith(".csv"):
                (test if any(t in f.split(".")[0] for t in ids) else train).append(os.path.join(f"{ds} data", f))
    return train, test


def read_cell(rel):
    """Raw cell with cycle index added before any row is dropped, as upstream does."""
    df = pd.read_csv(os.path.join(DATA, rel))
    df.insert(df.shape[1] - 1, CYCLE, np.arange(df.shape[0]))
    return df.astype(float)


def drop_nonfinite(df):
    """Uses each row alone, so it needs no future data and no label statistics."""
    return df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)


def upstream_filter(df):
    """LOOK-AHEAD, replication only: 3-sigma on full-life mean and std of every column, including the label."""
    df = drop_nonfinite(df)
    out = set()
    for c in df.columns:
        s = df[c]
        out.update(np.where((s.mean() - 3 * s.std() > s) | (s.mean() + 3 * s.std() < s))[0].tolist())
    return df.drop(sorted(out)).reset_index(drop=True)


def features(df):
    return df.drop(columns=LABEL)


def scale_range(f, lo, hi):
    """Min-max to [-1, 1] with given bounds. A constant column maps to -1 and values outside stay outside."""
    span = np.where(hi > lo, hi - lo, 1.0)
    return 2 * (f - lo) / span - 1


def fit_range(frames):
    """Bounds from a list of feature frames. Pass only source training cells."""
    all_f = pd.concat(frames)
    return all_f.min().values, all_f.max().values


def scale_full_life(df):
    """LOOK-AHEAD, replication only: per-cell bounds from the whole life."""
    f = features(df)
    return scale_range(f.values, f.min().values, f.max().values)


def scale_first_k(df, k):
    """Per-cell bounds from the first k rows only; later rows may leave [-1, 1]."""
    f = features(df)
    return scale_range(f.values, f.iloc[:k].min().values, f.iloc[:k].max().values)


def soh(df, ds):
    return df[LABEL].values / NOMINAL[ds]


def stored_rows(rels, ds):
    """Cycle index and SOH for the rows the upstream pipeline keeps: filtered, without each cell's last row."""
    c, y = [], []
    for r in rels:
        d = upstream_filter(read_cell(r))
        c.append(d[CYCLE].values[:-1])
        y.append(soh(d, ds)[:-1])
    return np.concatenate(c), np.concatenate(y)


def all_rows(rels, ds):
    """Cycle index and SOH for every finite row, as a deployed model would meet them."""
    c, y = [], []
    for r in rels:
        d = drop_nonfinite(read_cell(r))
        c.append(d[CYCLE].values)
        y.append(soh(d, ds))
    return np.concatenate(c), np.concatenate(y)
