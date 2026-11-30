"""Applies the pilot's decision rules to analyze.py's outputs. Run analyze.py first. Writes outputs/rule_check.csv and prints a report.

Rule 1, skill: beat the best source-only baseline on the same rows. Rule 2: clipped source-range inputs become the main
deployable rung if clipping lowers mean RMSE on most pairs. Rule 3: first_k enters the main test if it falls between
source_range and full_life on at least 3 of 5 pairs. Coverage hypothesis: RMSE rises with out-of-range share.
Best baseline = lowest RMSE among constant, linear, sqrt and exp on the scored rows. Picking it on those rows favours the baseline.
"""
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
K = 50
RUNGS = ("source_range", "source_clip", "first_k", "full_life")
MODELS = ("B1_PINN", "B2_data_only")
FITS = ("constant", "linear", "sqrt", "exp")
LARGE = ("XJTU_to_MIT", "MIT_to_XJTU", "MIT_to_HUST")


def read(root, name):
    with open(os.path.join(root, "outputs", name), newline="") as f:
        return list(csv.DictReader(f))


def cell_lives(root, pair):
    folder = sorted(glob.glob(os.path.join(root, "runs", pair, "source_range", "B1_PINN", "seed_*")))[0]
    m = np.load(os.path.join(folder, "meta.npz"))
    return {int(c): int(((m["cell"] == c) & (m["cycle"] >= K)).sum()) for c in np.unique(m["cell"])}


def main(tag="pilot_v1"):
    root = os.path.join(HERE, tag)
    runs = read(root, "runs.csv")
    cells = read(root, "cells.csv")
    with open(os.path.join(root, "outputs", "baselines.json")) as f:
        base = json.load(f)
    pairs = sorted(base)
    print("runs scored", sum(r["rung"] != "source_clip" for r in runs))

    def vals(pair, rung, model):
        got = {r["seed"]: float(r["rmse"]) for r in runs if (r["pair"], r["rung"], r["model"]) == (pair, rung, model)}
        return [got[s] for s in sorted(got)]

    out = []
    print("\npair | rung | model | mean | seed min-max | best baseline | seeds beating it | prior wins")
    for pair in pairs:
        best = min(FITS, key=lambda n: base[pair][n])
        for rung in RUNGS:
            p, d = vals(pair, rung, MODELS[0]), vals(pair, rung, MODELS[1])
            wins = sum(a < b for a, b in zip(p, d))
            for model, v in zip(MODELS, (p, d)):
                beats = sum(x < base[pair][best] for x in v)
                out.append(dict(pair=pair, rung=rung, model=model, mean=np.mean(v), low=min(v), high=max(v), best=best,
                                best_rmse=base[pair][best], mean_beats=np.mean(v) < base[pair][best], seeds_beating=beats,
                                prior_wins=wins))
                print(f"{pair:22s}{rung:14s}{model:14s}{np.mean(v):.4f} {min(v):.4f}-{max(v):.4f} "
                      f"{best} {base[pair][best]:.4f} {beats}/3 {wins}/3")
    with open(os.path.join(root, "outputs", "rule_check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    print("\nClipping lowers mean RMSE (rule 2)")
    for model in MODELS:
        n = sum(np.mean(vals(p, "source_clip", model)) < np.mean(vals(p, "source_range", model)) for p in pairs)
        print(f"  {model}: {n}/{len(pairs)} pairs")

    print("\nfirst_k strictly between the outer rungs (rule 3)")
    for low in ("source_range", "source_clip"):
        for model in MODELS:
            n = 0
            for p in pairs:
                a, b, c = (np.mean(vals(p, r, model)) for r in (low, "first_k", "full_life"))
                n += min(a, c) < b < max(a, c)
            print(f"  against {low}, {model}: {n}/{len(pairs)} pairs")

    print("\nCoverage hypothesis: pair level, source_range")
    shares = [base[p]["oor_share"] for p in pairs]
    for model in MODELS:
        s = spearmanr(shares, [np.mean(vals(p, "source_range", model)) for p in pairs])
        print(f"  {model}: rho {s.statistic:+.2f} p {s.pvalue:.3f} pairs {len(pairs)}")

    print("\nCoverage hypothesis: per cell, with cell life as a possible confound")
    for pair in LARGE:
        lives = cell_lives(root, pair)
        for rung in ("source_range", "source_clip"):
            for model in MODELS:
                c = [r for r in cells if (r["pair"], r["rung"], r["model"]) == (pair, rung, model)]
                ids = sorted({int(r["cell"]) for r in c})
                x = [np.mean([float(r["oor"]) for r in c if int(r["cell"]) == i]) for i in ids]
                y = [np.mean([float(r["rmse"]) for r in c if int(r["cell"]) == i]) for i in ids]
                z = [lives[i] for i in ids]
                print(f"  {pair:12s}{rung:14s}{model:14s}rmse~oor {spearmanr(x, y).statistic:+.2f} "
                      f"(p {spearmanr(x, y).pvalue:.3f})  oor~life {spearmanr(x, z).statistic:+.2f}  "
                      f"rmse~life {spearmanr(y, z).statistic:+.2f}  cells {len(ids)}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
