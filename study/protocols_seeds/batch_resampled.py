"""Post hoc: the pooled XJTU one-cell `prior - none` of the m3 runs with batches resampled as well as seeds (4,000
resamples), and the median paired difference over batches and seeds. Reads results.jsonl only.

Usage: python batch_resampled.py [protocols_v1]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TAG = sys.argv[1] if len(sys.argv) > 1 else "protocols_v1"


def main():
    recs = [json.loads(x) for x in open(os.path.join(HERE, TAG, "results.jsonl"))]
    d = pd.DataFrame([dict(batch=r["batch"], arm=r["arm"], seed=r["seed"], rmse=r["rmse"]) for r in recs
                      if r["data"] == "XJTU" and r["n"] == 1 and r["arm"] in ("prior", "none")])
    w = d.pivot_table(index=["batch", "seed"], columns="arm", values="rmse")
    diff = (w["prior"] - w["none"]).unstack("batch")  # seeds x batches
    rng = np.random.default_rng(1)
    reps = []
    for _ in range(4000):
        b = rng.integers(0, diff.shape[1], diff.shape[1])
        reps.append(np.mean([diff.iloc[rng.integers(0, diff.shape[0], diff.shape[0]), j].mean() for j in b]))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    print(f"XJTU, one training cell, prior - none: {diff.values.mean():.4f} (95% {lo:.4f} to {hi:.4f}), batches and seeds resampled")
    print(f"median paired difference {np.median(diff.values):.4f}; batches with the prior worse: {int((diff.mean() > 0).sum())} of {diff.shape[1]}")


if __name__ == "__main__":
    main()
