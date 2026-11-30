"""Summarises controls_v1, scored like the pilot: clipped source range, target rows at cycle index >= 50.

Writes controls_v1/outputs/controls.csv and prints each variant's mean RMSE, seed range and comparison with `both` and the best baseline.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
K = 50
FITS = ("constant", "linear", "sqrt", "exp")
ORDER = ["both", "none", "pde_only", "mono_only", "weak", "strong", "upstream_mit_old", "upstream_mit_new", "upstream_hust_new",
         "wrong_direction", "smooth_generic", "weight_decay", "shuffled_time", "F_without_u_t"]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main(tag="controls_v1"):
    root = os.path.join(HERE, tag)
    os.makedirs(os.path.join(root, "outputs"), exist_ok=True)
    with open(os.path.join(HERE, "pilot_v1", "outputs", "baselines.json")) as f:
        base = json.load(f)
    rows = []
    for folder in sorted(glob.glob(os.path.join(root, "runs", "*", "*", "seed_*"))):
        pair, variant, seed = folder.split(os.sep)[-3:]
        m = np.load(os.path.join(folder, "meta.npz"))
        p = np.load(os.path.join(folder, "pred_label.npy")).ravel()
        n = len(m["y"])
        keep = m["cycle"] >= K
        rows.append(dict(pair=pair, variant=variant, seed=seed, raw=rmse(p[:n][keep], m["y"][keep]), clip=rmse(p[n:2 * n][keep], m["y"][keep])))
    with open(os.path.join(root, "outputs", "controls.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("runs", len(rows))

    def vals(pair, variant, key="clip"):
        got = {r["seed"]: r[key] for r in rows if (r["pair"], r["variant"]) == (pair, variant)}
        return [got[s] for s in sorted(got)]

    for pair in sorted(base):
        best = min(FITS, key=lambda n: base[pair][n])
        ref = vals(pair, "both")
        print(f"\n{pair}: best baseline {best} {base[pair][best]:.4f}. variant | clip mean | seed range | beats `both` | seeds beating baseline | raw mean")
        for v in sorted(ORDER, key=lambda x: np.mean(vals(pair, x))):
            c = vals(pair, v)
            print(f"  {v:18s} {np.mean(c):.4f} {min(c):.4f}-{max(c):.4f} {sum(a < b for a, b in zip(c, ref))}/3 "
                  f"{sum(x < base[pair][best] for x in c)}/3 {np.mean(vals(pair, v, 'raw')):.4f}")

    print("\nMean rank across pairs, clipped (1 is best)")
    ranks = {v: [] for v in ORDER}
    for pair in base:
        order = sorted(ORDER, key=lambda x: np.mean(vals(pair, x)))
        for v in ORDER:
            ranks[v].append(order.index(v) + 1)
    for v in sorted(ORDER, key=lambda x: np.mean(ranks[x])):
        print(f"  {v:18s} {np.mean(ranks[v]):5.1f}  {ranks[v]}")
    print("  pair order:", list(base))


if __name__ == "__main__":
    main(*sys.argv[1:2])
