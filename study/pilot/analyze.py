"""Summarises the pilot. All scores use target rows at cycle index >= 50, so every rung and baseline sees the same rows.

Skill = 1 - RMSE / RMSE(source-mean constant); above 0 means better than the constant.
"k labels" removes each cell's mean error over its first 50 rows, using predictions from the same model.
The persistence baseline predicts each cell's mean SOH over those rows. Writes outputs/*.csv and prints a table.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "foundations"))
import baselines as bl
import sohdata as sd

K = 50


def score(pred, m):
    keep = m["cycle"] >= K
    return bl.rmse(pred[keep], m["y"][keep])


def offset_corrected(pred, m):
    out = pred.copy()
    for c in np.unique(m["cell"]):
        i = m["cell"] == c
        early = i & (m["cycle"] < K)
        out[i] += (m["y"][early] - pred[early]).mean()
    return out


def persistence(m):
    out = np.zeros_like(m["y"])
    for c in np.unique(m["cell"]):
        i = m["cell"] == c
        out[i] = m["y"][i & (m["cycle"] < K)].mean()
    return out


def main(tag="pilot_v1"):
    root = os.path.join(HERE, tag)
    os.makedirs(os.path.join(root, "outputs"), exist_ok=True)
    rows, cell_rows, base_rows = [], [], {}
    for folder in sorted(glob.glob(os.path.join(root, "runs", "*", "*", "*", "seed_*"))):
        pair, rung, model, seed = folder.split(os.sep)[-4:]
        if not os.path.exists(os.path.join(folder, "pred_label.npy")):
            continue
        m = dict(np.load(os.path.join(folder, "meta.npz")))
        p = np.load(os.path.join(folder, "pred_label.npy")).ravel()
        n = len(m["y"])
        src, tgt = pair.split("_to_")
        if pair not in base_rows:
            sc, sy = sd.stored_rows(sd.split_files(src)[0], sd.dataset_of(src))
            base = {name: score(fit(sc, sy)(m["cycle"]), m) for name, fit in bl.FITS.items()}
            base["persistence_k_labels"] = score(persistence(m), m)
            base["oor_share"] = float(m["oor"][m["cycle"] >= K].mean())
            base["rows_any_oor"] = float((m["oor"][m["cycle"] >= K] > 0).mean())
            base_rows[pair] = base
        const = base_rows[pair]["constant"]
        variants = {rung: p[:n]}
        if rung == "source_range":
            variants["source_clip"] = p[n:2 * n]
        for name, q in variants.items():
            r0, r1 = score(q, m), score(offset_corrected(q, m), m)
            rows.append(dict(pair=pair, rung=name, model=model, seed=seed, rmse=r0, skill=1 - r0 / const, rmse_k_labels=r1))
            if name in ("source_range", "source_clip", "full_life"):
                for c in np.unique(m["cell"]):
                    i = (m["cell"] == c) & (m["cycle"] >= K)
                    if i.sum():
                        cell_rows.append(dict(pair=pair, rung=name, model=model, seed=seed, cell=int(c),
                                              rmse=bl.rmse(q[i], m["y"][i]), oor=float(m["oor"][i].mean())))
    for name, data in (("runs", rows), ("cells", cell_rows)):
        with open(os.path.join(root, "outputs", f"{name}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    with open(os.path.join(root, "outputs", "baselines.json"), "w") as f:
        json.dump(base_rows, f, indent=1)

    print("pair | rung | PINN rmse | data-only rmse | PINN skill | PINN wins | PINN k-label rmse | data-only k-label rmse")
    for pair in sorted(base_rows):
        b = base_rows[pair]
        print(f"\n{pair}: constant {b['constant']:.4f} linear {b['linear']:.4f} sqrt {b['sqrt']:.4f} exp {b['exp']:.4f} "
              f"persistence(k labels) {b['persistence_k_labels']:.4f} OOR feature share {b['oor_share']:.3f} rows with any OOR {b['rows_any_oor']:.3f}")
        for rung in ("source_range", "source_clip", "first_k", "full_life"):
            get = lambda mod, k: {r["seed"]: r[k] for r in rows if r["pair"] == pair and r["rung"] == rung and r["model"] == mod}
            a, d = get("B1_PINN", "rmse"), get("B2_data_only", "rmse")
            if not a or not d:
                continue
            both = sorted(set(a) & set(d))
            wins = sum(a[s] < d[s] for s in both)
            al, dl = get("B1_PINN", "rmse_k_labels"), get("B2_data_only", "rmse_k_labels")
            print(f"  {rung:13s} {np.mean(list(a.values())):.4f} {np.mean(list(d.values())):.4f} "
                  f"skill {np.mean(list(get('B1_PINN', 'skill').values())):+.2f} wins {wins}/{len(both)} "
                  f"k-labels {np.mean(list(al.values())):.4f} {np.mean(list(dl.values())):.4f}")

    print("\nWithin-pair check: Spearman correlation of per-cell RMSE with OOR share, source_range")
    from scipy.stats import spearmanr
    for pair in sorted(base_rows):
        for mod in ("B1_PINN", "B2_data_only"):
            c = [r for r in cell_rows if r["pair"] == pair and r["rung"] == "source_range" and r["model"] == mod]
            if len({r["cell"] for r in c}) > 3:
                ids = sorted({r["cell"] for r in c})
                x = [np.mean([r["oor"] for r in c if r["cell"] == i]) for i in ids]
                y = [np.mean([r["rmse"] for r in c if r["cell"] == i]) for i in ids]
                s = spearmanr(x, y)
                print(f"  {pair} {mod}: rho {s.statistic:+.2f} p {s.pvalue:.3f} cells {len(ids)}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
