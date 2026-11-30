"""Analysis of the m3 runs (the public scripts' per-batch and small-sample protocols), written before the runs.
Exploratory: 2,000 resamples, no correction. Paired differences use the same seed in the same setting; pooled estimates
average over settings.

Usage: python analyze_protocols.py [protocols_v1]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TAG = sys.argv[1] if len(sys.argv) > 1 else "protocols_v1"
ROOT = os.path.join(HERE, TAG)
OUT = os.path.join(ROOT, "outputs")
BOOT = 2000
CONTRASTS = [("prior", "none"), ("pde", "none"), ("pair", "none"), ("prior", "pde"),
             ("prior_shared", "none"), ("prior_shared", "prior")]


def load():
    recs = [json.loads(x) for x in open(os.path.join(ROOT, "results.jsonl"))]
    runs = pd.DataFrame([dict(data=r["data"], batch=str(r["batch"]), n=0 if r["n"] is None else r["n"], arm=r["arm"],
                              seed=r["seed"], rmse=r["rmse"], mae=r["mae"], secs=r["secs"]) for r in recs])
    cells = pd.DataFrame([dict(data=r["data"], batch=str(r["batch"]), n=0 if r["n"] is None else r["n"], arm=r["arm"],
                               seed=r["seed"], cell=c["file"], rmse=c["rmse"]) for r in recs for c in r["cells"]])
    return recs, runs, cells


def protocols(runs):
    """Label -> list of settings (data, batch, n); n = 0 is the full training set or one model per batch."""
    s = runs[["data", "batch", "n"]].drop_duplicates()
    out = {}
    for data in ("XJTU", "MIT", "HUST", "TJU"):
        d = s[s.data == data]
        full = [tuple(x) for x in d[d.n == 0].values]
        if full:
            out[f"{data} {'per batch' if data in ('XJTU', 'TJU') else 'full training set'}"] = full
        for n in sorted(d[d.n > 0].n.unique()):
            out[f"{data} small sample n={n}"] = [tuple(x) for x in d[d.n == n].values]
        if d[d.n > 0].n.nunique() > 1:
            out[f"{data} small sample, all n"] = [tuple(x) for x in d[d.n > 0].values]
    return out


def paired(frame, settings, a, b, by):
    """Per setting: array of paired differences a - b over seeds (rows) and, for cells, cells (columns)."""
    out = []
    for key in settings:
        f = frame[(frame.data == key[0]) & (frame.batch == key[1]) & (frame.n == key[2])]
        pa = f[f.arm == a].pivot_table(index="seed", columns=by, values="rmse")
        pb = f[f.arm == b].pivot_table(index="seed", columns=by, values="rmse")
        if pa.empty or pb.empty:
            return None
        d = (pa - pb).dropna(how="all")
        out.append(d.values)
    return out


def boot(diffs, rng, cells):
    """Mean over settings of each setting's mean difference; resample seeds (and cells) within setting."""
    est = float(np.mean([np.nanmean(d) for d in diffs]))
    reps = np.empty(BOOT)
    for k in range(BOOT):
        vals = []
        for d in diffs:
            i = rng.integers(0, d.shape[0], d.shape[0])
            x = d[i]
            if cells:
                x = x[:, rng.integers(0, d.shape[1], d.shape[1])]
            vals.append(np.nanmean(x))
        reps[k] = np.mean(vals)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return est, float(lo), float(hi)


def main():
    os.makedirs(OUT, exist_ok=True)
    recs, runs, cells = load()
    runs["setting"] = runs.data + "_" + runs.batch + "_n" + runs.n.astype(str)
    rng = np.random.default_rng(20261130)
    rows = []
    for label, settings in protocols(runs).items():
        for a, b in CONTRASTS:
            for unit, frame, by in (("run", runs.assign(unit="all"), "unit"), ("cell", cells, "cell")):
                diffs = paired(frame, settings, a, b, by)
                if diffs is None:
                    continue
                est, lo, hi = boot(diffs, rng, unit == "cell")
                rows.append(dict(protocol=label, contrast=f"{a} - {b}", unit=unit, settings=len(settings),
                                 seeds=int(np.mean([d.shape[0] for d in diffs])), estimate=est, low=lo, high=hi))
    con = pd.DataFrame(rows)
    con.to_csv(os.path.join(OUT, "contrasts.csv"), index=False)
    means = runs.groupby(["data", "batch", "n", "arm"]).rmse.agg(["mean", "std", "count"]).reset_index()
    means.to_csv(os.path.join(OUT, "means.csv"), index=False)
    per_setting = []
    for (data, batch, n), f in runs.groupby(["data", "batch", "n"]):
        p = f.pivot_table(index="seed", columns="arm", values="rmse")
        for a, b in CONTRASTS:
            if a in p and b in p:
                d = (p[a] - p[b]).dropna()
                per_setting.append(dict(data=data, batch=batch, n=n, contrast=f"{a} - {b}", mean=d.mean(), sd=d.std(), seeds=len(d),
                                        share_negative=float((d < 0).mean())))
    pd.DataFrame(per_setting).to_csv(os.path.join(OUT, "per_setting.csv"), index=False)
    summary = dict(runs=len(recs), cpu_secs=round(runs.secs.sum()), settings=int(runs.setting.nunique()))
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    pd.set_option("display.width", 200)
    print(summary)
    show = con[con.unit == "run"][["protocol", "contrast", "settings", "seeds", "estimate", "low", "high"]]
    print(show.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
